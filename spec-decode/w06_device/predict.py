# W06 · 실측 전에 판정식으로 예측을 적는다 (W06 실험설계 2단계)
#   python predict.py <저장폴더>   → <저장폴더>/prediction.json, prediction.md
# 입력 (모두 같은 폴더): env_card.json(BW), d_bench.json(d), r_only.json(r), model_bytes.json(B)
#   K 는 CUDA·같은 torch/transformers 에서 기기와 무관한 상수 (W05 3090 두 호스트 모두 8B 2,038 / 0.6B 1,590)
#   α 는 W04·W05 en→ko 0.6B 실측 평균 (환경변수 ALPHA 로 바꿀 수 있음. 바꿨다면 이유를 노션에 함께 적는다)
#
#   T_step ≈ max(K × d, B ÷ BW)
#   c      = T_step(draft) ÷ T_step(target)
#   τ(γ)   = (1 − α^(γ+1)) ÷ (1 − α)
#   S(γ)   = τ(γ) ÷ (γ × c + r(γ+1))
#   판정   : 모든 γ에서 S < 1 → 끄기, 아니면 S 최대 γ 로 켜기 (S > 1.1 기준도 함께 적는다. 기준은 회의에서 정함)
#
# 두 식을 같이 적는다 (2026-11-27 결정):
#   v1 기존 식   T_step ≈ max(K × d, B ÷ BW)
#   v2 보정 식   T_step ≈ max(K × d × D_SCALE, B ÷ (BW × BW_EFF))
#     D_SCALE = 2.16 : RTX 4090 · i7-12700K 에서 0.6B 실측 1토큰 ÷ K (6.07 µs) ÷ 작은 커널 d (2.81 µs)
#     BW_EFF  = 0.870: 같은 기기에서 8B B÷BW (17.81 ms) ÷ 실측 1토큰 (20.47 ms)
#     → 4090 결과를 보고 정한 값이라 4090 에서는 검증이 아니다. 다음 기기부터는 이 값을 고정한 채 예측을 먼저 적는다.
#       값을 바꾸려면 v3 로 새로 만들고, 바꾼 뒤 측정한 기기부터 적용한다.
#
# 이미 prediction.json 이 있으면 덮어쓰지 않는다 (실측을 본 뒤 예측을 고치지 않는다). 꼭 다시 써야 하면 FORCE=1.
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

K_T = int(os.environ.get("K_TARGET", 2038))
K_D = int(os.environ.get("K_DRAFT", 1590))
ALPHA = float(os.environ.get("ALPHA", 0.615))
D_SCALE, BW_EFF = 2.16, 0.870  # v2 보정 상수 (고정. 환경변수로 못 바꾼다)
GAMMAS = range(1, 9)
CTX = "ctx_en"  # en→ko 는 영어 원문 문맥


def t_step(K, d_us, B, bw, d_scale=1.0, bw_eff=1.0):
    tk, tb = K * d_us * d_scale * 1e-6, B / (bw * bw_eff * 1e9)
    return max(tk, tb), tk, tb, "디스패치(K×d)" if tk >= tb else "대역폭(B÷BW)"


def predict(bw, d_us, r, b_t, b_d, alpha=ALPHA, k_t=K_T, k_d=K_D, d_scale=1.0, bw_eff=1.0):
    Tt, tkt, tbt, bt = t_step(k_t, d_us, b_t, bw, d_scale, bw_eff)
    Td, tkd, tbd, bd = t_step(k_d, d_us, b_d, bw, d_scale, bw_eff)
    c = Td / Tt
    S = {}
    for g in GAMMAS:
        tau = (1 - alpha ** (g + 1)) / (1 - alpha)
        S[g] = dict(tau=round(tau, 4), r=round(r[g + 1], 4), S=round(tau / (g * c + r[g + 1]), 4))
    best = max(GAMMAS, key=lambda g: S[g]["S"])
    smax = S[best]["S"]
    return dict(
        target=dict(T_ms=round(Tt * 1e3, 3), KxD_ms=round(tkt * 1e3, 3), B_over_BW_ms=round(tbt * 1e3, 3), bottleneck=bt),
        draft=dict(T_ms=round(Td * 1e3, 3), KxD_ms=round(tkd * 1e3, 3), B_over_BW_ms=round(tbd * 1e3, 3), bottleneck=bd),
        c=round(c, 4), S=S, best_gamma=best, S_max=smax,
        decision_S_gt_1="켜기" if smax > 1 else "끄기", decision_S_gt_1_1="켜기" if smax > 1.1 else "끄기")


def main():
    out = Path(sys.argv[1])
    dst = out / "prediction.json"
    if dst.exists() and os.environ.get("FORCE") != "1":
        sys.exit(f"❌ {dst} 가 이미 있습니다. 예측은 실측 전에 한 번만 적습니다 (다시 써야 하면 FORCE=1, 그 사실을 노션에 남길 것).")
    env = json.loads((out / "env_card.json").read_text(encoding="utf-8"))
    dj = json.loads((out / "d_bench.json").read_text(encoding="utf-8"))
    rj = json.loads((out / "r_only.json").read_text(encoding="utf-8"))[CTX]
    mb = json.loads((out / "model_bytes.json").read_text(encoding="utf-8"))
    bw, d_us = env["effective_bandwidth_GBps"], dj["d_us"]
    # 흔들린 미니 측정으로 예측을 고정하지 않는다 (W05 5600X: 공유 CPU에서 앞뒤 차이 16~24%)
    if rj["target_again_drift"] > 0.10:
        sys.exit(f"❌ r 측정 앞뒤 차이 {rj['target_again_drift'] * 100:.1f}% > 10%. {out / 'r_only.json'} 을 지우고 prep 을 다시 실행하세요.")
    v = next(iter(dj.get("variants", {}).values()), None)
    if v and v["max_us"] > 1.5 * v["min_us"]:
        sys.exit(f"❌ d 측정 20회 중 최대/최소 = {v['max_us']}/{v['min_us']} µs (1.5배 초과). {out / 'd_bench.json'} 을 지우고 prep 을 다시 실행하세요.")
    r = {int(k): v for k, v in rj["r"].items()}
    b_t, b_d = mb["Qwen3-8B"], mb["Qwen3-0.6B"]
    p = predict(bw, d_us, r, b_t, b_d)
    p2 = predict(bw, d_us, r, b_t, b_d, d_scale=D_SCALE, bw_eff=BW_EFF)
    now = datetime.now(timezone.utc)
    rec = dict(
        created_utc=now.isoformat(timespec="seconds"),
        created_kst=(now + timedelta(hours=9)).strftime("%Y-%m-%d %H:%M KST"),
        device=os.environ.get("DEVICE", ""), gpu=env.get("gpu_name"), cpu=next((l.split(":", 1)[1].strip() for l in env.get("cpu", "").splitlines() if l.startswith("Model name")), ""),
        inputs=dict(BW_GBps=bw, d_us=d_us, r_ctx=CTX, r=r, r_drift=rj["target_again_drift"], B_target_bytes=b_t,
                    B_draft_bytes=b_d, K_target=K_T, K_draft=K_D, alpha=ALPHA, v2_D_SCALE=D_SCALE, v2_BW_EFF=BW_EFF),
        prediction=p, prediction_v2=p2)
    body = json.dumps(rec, indent=2, ensure_ascii=False)
    sha = hashlib.sha256(body.encode()).hexdigest()

    L = [f"# 예측 · {rec['device'] or rec['gpu']}  ({rec['created_kst']})", "",
         f"sha256(prediction.json) = `{sha[:16]}`  — 실측 뒤 이 값이 그대로면 예측을 고치지 않았다는 뜻", "",
         "## 기기 값 (실측 전 미니 측정)", "",
         "| BW (GB/s) | d (µs) | r(2) | r(5) | r(9) | B target / draft (GB) | K target / draft | α |",
         "|---:|---:|---:|---:|---:|---|---|---:|",
         f"| {bw} | {d_us} | {r[2]:.3f} | {r[5]:.3f} | {r[9]:.3f} | {b_t / 1e9:.2f} / {b_d / 1e9:.2f} | {K_T} / {K_D} | {ALPHA} |", "",
         "## 1토큰 시간 예측 (v1 기존 식 / v2 보정 식)", "",
         "| 식 | 모델 | K×d (ms) | B÷BW (ms) | 예측 T_step (ms) | 병목 |", "|---|---|---:|---:|---:|---|"]
    for tag, pp in (("v1", p), ("v2", p2)):
        for name, k in (("교수 Qwen3-8B", "target"), ("조교 Qwen3-0.6B", "draft")):
            v = pp[k]
            L.append(f"| {tag} | {name} | {v['KxD_ms']} | {v['B_over_BW_ms']} | **{v['T_ms']}** | {v['bottleneck']} |")
    L += ["", f"v2 보정 상수: d × {D_SCALE}, BW × {BW_EFF} (RTX 4090 · i7-12700K 에서 정해 고정)", "",
          f"**c 예측 = v1 {p['c']:.3f} / v2 {p2['c']:.3f}**", "", "## γ별 S 예측", "",
          "| 식 | " + " | ".join(f"γ{g}" for g in GAMMAS) + " |", "|---|" + "---:|" * len(GAMMAS)]
    for tag, pp in (("v1", p), ("v2", p2)):
        L.append(f"| {tag} | " + " | ".join(f"{pp['S'][g]['S']:.3f}" for g in GAMMAS) + " |")
    L.append("")
    for tag, pp in (("v1 기존 식", p), ("v2 보정 식", p2)):
        L.append(f"**{tag} 판정: {pp['decision_S_gt_1']} (S > 1 기준) / {pp['decision_S_gt_1_1']} (S > 1.1 기준) · 가장 좋은 γ = {pp['best_gamma']} (S {pp['S_max']:.3f})**  ")
    (out / "prediction.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    dst.write_text(body, encoding="utf-8")  # 표를 다 만든 뒤에 쓴다 (중간에 실패하면 예측 파일이 남지 않게)
    print("\n".join(L))


if __name__ == "__main__":
    main()
