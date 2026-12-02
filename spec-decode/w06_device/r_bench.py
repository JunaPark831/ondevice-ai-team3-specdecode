# W06 · 기기 값 r(k): target 이 k토큰을 한 번에 처리하는 시간 ÷ 1토큰 시간  (spec-decode 폴더에서 실행)
#   SD_DEVICE=cuda .venv/bin/python r_bench.py <저장폴더>   → <저장폴더>/r_only.json
# 예측 전에 잴 수 있는 기기 값만 잰다: target 하나만 올린다 (draft 는 올리지 않음 → c 는 아직 모름).
# 문맥은 lang.py costs 와 같다 (n_online=20 표본의 첫 문장, ctx_en = en→ko, ctx_ko = ko→en).
# 예측을 흐리지 않도록 화면에는 r 비율만 찍는다. 절대 시간(ms)은 파일에만 남긴다 → 예측을 적기 전에 열어 보지 않는다.
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, ".")
import lang  # noqa: E402
from bench import fwd_time  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

KS = range(1, 26)


def main():
    out = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained("models/Qwen3-8B")
    _, sents = lang.rows_with_prompts(out, tok)
    sid0 = sorted(random.Random(1).sample(sorted(sents), 20))[0]
    ctxs = {name: lang.encode(tok, lang.prompt(s, t, sents[sid0][s])) for name, (s, t) in {"ctx_en": ("en", "ko"), "ctx_ko": ("ko", "en")}.items()}
    target = lang.load_model("models/Qwen3-8B")
    for _ in range(3):  # 워밍업
        fwd_time(target, ctxs["ctx_en"], 8, reps=3)
    res = {}
    for name, c in ctxs.items():
        t = {k: fwd_time(target, c, k, reps=20) for k in KS}
        again = fwd_time(target, c, 1, reps=20)
        res[name] = dict(ctx_len=len(c), t_s={k: v for k, v in t.items()}, r={k: round(t[k] / t[1], 4) for k in KS},
                         target_again_drift=round(abs(again / t[1] - 1), 4))
        drift = res[name]["target_again_drift"] * 100
        print(f"{name} ({len(c)} 토큰) 앞뒤 차이 {drift:.1f}%" + ("  ⚠️ 10% 초과 → 다시 재기 권장" if drift > 10 else ""), flush=True)
        print("  " + "  ".join(f"r({k})={res[name]['r'][k]:.3f}" for k in range(2, 10)), flush=True)
    (out / "r_only.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
