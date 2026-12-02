# W06 · 기기 1대 결과 요약: 예측 vs 실측 (표준 라이브러리만)
#   python3 summarize_w06.py <저장폴더>   → 화면 출력 (run_w06.sh 가 summary_w06.md 로 저장)
# 정의는 W05 summarize_3090.py 와 같다
#   speedup = SD decode tok/s ÷ 같은 블록 앞뒤 vanilla decode tok/s 평균 (TTFT 제외), 드리프트로 다시 잰 블록은 다시 잰 쪽
#   α = 문장별 수락 ÷ (수락 + 거절) 평균, τ = 문장별 (새 토큰 − 1) ÷ 라운드 평균, CI = 문장 bootstrap 5,000회 95%
#   비용 예측 = 실측 τ ÷ (γ·실측 c + 실측 r(γ+1))  ← 식의 어느 단계가 틀렸는지 찾을 때 쓰는 중간값
import csv
import json
import random
import statistics
import sys
from pathlib import Path


def boot(xs, n=5000, seed=0):
    rnd = random.Random(seed)
    ms = sorted(statistics.fmean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def measured(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    blocks = {}
    for r in rows:
        if (r["src"], r["tgt"]) != ("en", "ko"):
            continue
        blocks.setdefault((r["src"], r["tgt"], r["sid"], r["attempt"]), []).append(r)
    best = {}
    for (s, t, sid, a), rs in blocks.items():
        if (s, t, sid) not in best or int(a) > int(best[(s, t, sid)][0]):
            best[(s, t, sid)] = (a, rs)
    conds, drifts, n_redo = {}, [], sum(1 for (a, _) in best.values() if int(a) > 0)
    for (s, t, sid), (a, rs) in best.items():
        v0 = float(next(r["decode_tps"] for r in rs if r["draft"] == "vanilla"))
        v1 = float(next(r["decode_tps"] for r in rs if r["draft"] == "vanilla_after"))
        drifts.append(abs(v1 / v0 - 1))
        for r in rs:
            if r["draft"].startswith("vanilla"):
                continue
            c = conds.setdefault(int(r["gamma"]), dict(sp=[], tau=[], alpha=[], same=0, n=0))
            c["sp"].append(float(r["decode_tps"]) / ((v0 + v1) / 2))
            A, R, J = int(r["accepted"]), int(r["rounds"]), int(r["rejects"])
            c["tau"].append((int(r["n_new"]) - 1) / R)
            if A + J:
                c["alpha"].append(A / (A + J))
            c["same"] += r["same"] == "True"
            c["n"] += 1
    return conds, drifts, n_redo, len(best)


def main():
    out = Path(sys.argv[1])
    pred = load_json(out / "prediction.json")
    costs = load_json(out / "costs_clean.json")
    diag = load_json(out / "diag_k.json")
    env = load_json(out / "env_card.json") or {}
    p = pred["prediction"] if pred else None
    # v1 = 기존 식, v2 = 보정 식 (4090 에서 정한 상수 고정. 예측 파일에 있을 때만)
    PV = [(t, x) for t, x in (("v1", p), ("v2", pred.get("prediction_v2") if pred else None)) if x]
    print(f"# W06 결과 · {pred.get('device') if pred else out.name}\n")
    if pred:
        print(f"GPU {pred.get('gpu')} · CPU {pred.get('cpu')} · 예측 작성 {pred['created_kst']}\n")

    cm = None
    if costs:
        cc = costs["clean"]["ctx_en"]
        t1 = cc["target"]["1"]
        cm = dict(T_t=t1 * 1e3, T_d=cc["drafts"]["Qwen3-0.6B"] * 1e3, c=cc["drafts"]["Qwen3-0.6B"] / t1,
                  r={int(k): v / t1 for k, v in cc["target"].items()}, drift=abs(cc["target_again_1"] / t1 - 1))
        print("## 1토큰 시간 · c (ctx_en, lang.py costs)\n")
        print("| 식 | 값 | 예측 | 실측 | 오차 |\n|---|---|---:|---:|---:|")
        if p:
            for tag, pp in PV:
                for lab, pk, mk in (("교수 8B T_step (ms)", pp["target"]["T_ms"], cm["T_t"]), ("조교 0.6B T_step (ms)", pp["draft"]["T_ms"], cm["T_d"]),
                                    ("c", pp["c"], cm["c"])):
                    print(f"| {tag} | {lab} | {pk:.3f} | {mk:.3f} | {(pk / mk - 1) * 100:+.1f}% |")
        else:
            print(f"| 교수 8B T_step (ms) | — | {cm['T_t']:.3f} | |\n| c | — | {cm['c']:.3f} | |")
        flag = "  ⚠️ 10% 초과 → 비용 재측정" if cm["drift"] > 0.10 else ""
        print(f"\n비용 측정 target 앞뒤 차이 {cm['drift'] * 100:.1f}%{flag}\n")

    files = sorted(out.glob("online_w06_*.csv"))
    if files:
        conds, drifts, n_redo, n_sent = measured(files[0])
        print(f"## SD γ 1~8 (en→ko, Qwen3-0.6B, 문장 {n_sent}개, 다시 잰 블록 {n_redo}개, vanilla 앞뒤 차이 최대 {max(drifts) * 100:.1f}%)\n")
        print("| γ | " + "".join(f"{t} 예측 S | {t} 오차 | " for t, _ in PV) + "실측 S [95% CI] | 비용 예측 (실측 τ·c·r) | α | τ | SD=vanilla 출력 |")
        print("|---:|" + "---:|---:|" * len(PV) + "---:|---:|---:|---:|---:|")
        best_m, smax_m = None, -1
        for g in sorted(conds):
            c = conds[g]
            sp = statistics.fmean(c["sp"]); lo, hi = boot(c["sp"])
            tau = statistics.fmean(c["tau"]); alpha = statistics.fmean(c["alpha"]) if c["alpha"] else float("nan")
            cp = f"{tau / (g * cm['c'] + cm['r'][g + 1]):.3f}" if cm and g + 1 in cm["r"] else "—"
            pcols = ""
            for _, pp in PV:
                ps = pp["S"].get(str(g), {}).get("S")  # JSON 키는 문자열
                pcols += f"{ps:.3f} | {(ps / sp - 1) * 100:+.1f}% | " if ps else "— | — | "
            print(f"| {g} | {pcols}{sp:.3f} [{lo:.3f}, {hi:.3f}] | {cp} | {alpha:.3f} | {tau:.3f} | {c['same']}/{c['n']} |")
            if sp > smax_m:
                best_m, smax_m = g, sp
        print("\n## 판정 비교\n\n| 식 | 비교 | 예측 | 실측 | 일치 |\n|---|---|---|---|---|")
        dm1, dm11 = ("켜기" if smax_m > 1 else "끄기"), ("켜기" if smax_m > 1.1 else "끄기")
        for tag, pp in PV:
            print(f"| {tag} | 켤지 말지 (S > 1) | {pp['decision_S_gt_1']} | {dm1} | {'✅' if pp['decision_S_gt_1'] == dm1 else '❌'} |")
            print(f"| {tag} | 켤지 말지 (S > 1.1) | {pp['decision_S_gt_1_1']} | {dm11} | {'✅' if pp['decision_S_gt_1_1'] == dm11 else '❌'} |")
            print(f"| {tag} | 가장 좋은 γ | {pp['best_gamma']} | {best_m} | {'✅' if pp['best_gamma'] == best_m else '❌'} |")
            print(f"| {tag} | 최고 S | {pp['S_max']:.3f} | {smax_m:.3f} | {(pp['S_max'] / smax_m - 1) * 100:+.1f}% |")
        if len(PV) > 1:
            print("\nv2 보정 상수는 RTX 4090 · i7-12700K 에서 정했다 → 그 기기에서는 검증이 아니라 맞춘 값이다.")

    if diag:
        print("\n## 진단 (SD 실측 뒤, ctx_en)\n")
        print("| 모델 | 1토큰 (ms) | 커널 수 K | GPU 계산 (ms) | GPU 계산 비율 | 1토큰÷K (µs) | GPU 사용률 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for n, v in diag["models"].items():
            print(f"| {n} | {v['wall_ms']} | {v['launches_per_fwd']} | {v['gpu_busy_ms']} | {v['gpu_busy_ratio'] * 100:.0f}% | {v['us_per_launch_wall']} | {v['gpu_util']}% |")
        if pred:
            print(f"\n예측에 쓴 K = {pred['inputs']['K_target']} / {pred['inputs']['K_draft']}, 직접 잰 d = {pred['inputs']['d_us']} µs, BW = {pred['inputs']['BW_GBps']} GB/s")
    if env:
        print(f"\n환경: torch {env.get('torch')} · transformers {env.get('transformers')} · 드라이버 {(env.get('gpu', '').split(',') + ['', '', ''])[2].strip()} · CPU 보임 {env.get('cpu_visible_to_container')}")


if __name__ == "__main__":
    main()
