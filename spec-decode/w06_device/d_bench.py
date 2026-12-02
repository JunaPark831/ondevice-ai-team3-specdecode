# W06 · 기기 값 d: 커널(작업 지시) 1개를 CPU가 GPU에 내보내는 시간
#   python d_bench.py <저장폴더>   → <저장폴더>/d_bench.json
# 방법 (W06 실험설계 ⑥): 아주 작은 커널을 수천 번 보낸 시간 ÷ 횟수. 워밍업 뒤 20회 median.
# GPU 쪽 계산은 몇 µs 안에 끝나는 크기라, 측정 시간은 CPU(파이썬 + PyTorch eager 디스패치 + 드라이버) 쪽이 정한다.
# 주 값은 "bf16 [1, 4096] add_" (모델의 hidden 크기와 같은 dtype·모양). 나머지는 크기에 무관한지 보는 참고값.
import json
import statistics
import sys
import time
from pathlib import Path

import torch

N, REPS = 5000, 20


def per_launch_us(fn):
    for _ in range(1000):  # 워밍업
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(N):
            fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) / N * 1e6)
    return round(statistics.median(ts), 2), round(min(ts), 2), round(max(ts), 2)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA 없음"
    dev = torch.device("cuda")
    h = torch.zeros(1, 4096, dtype=torch.bfloat16, device=dev)
    s = torch.zeros(1, dtype=torch.float32, device=dev)
    big = torch.zeros(1, 65536, dtype=torch.bfloat16, device=dev)
    w = torch.zeros(64, 64, dtype=torch.bfloat16, device=dev)
    x = torch.zeros(1, 64, dtype=torch.bfloat16, device=dev)
    variants = {
        "add_bf16_1x4096 (주 값)": lambda: h.add_(1.0),
        "add_fp32_1": lambda: s.add_(1.0),
        "add_bf16_1x65536": lambda: big.add_(1.0),
        "matmul_bf16_1x64x64": lambda: torch.matmul(x, w),
    }
    res = {}
    for name, fn in variants.items():
        med, lo, hi = per_launch_us(fn)
        res[name] = dict(median_us=med, min_us=lo, max_us=hi)
        print(f"{name:28s} {med:7.2f} µs/커널  (min {lo}, max {hi})", flush=True)
    d = res["add_bf16_1x4096 (주 값)"]["median_us"]
    card = dict(d_us=d, method=f"bf16 [1,4096] add_ {N}회 연속 실행 시간 ÷ {N}, {REPS}회 median, 워밍업 1000회",
                variants=res, torch_threads=torch.get_num_threads(), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0))
    (out / "d_bench.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"d = {d} µs", flush=True)


if __name__ == "__main__":
    main()
