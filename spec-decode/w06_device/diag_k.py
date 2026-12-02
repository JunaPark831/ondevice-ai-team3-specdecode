# W06 · 실측 뒤 진단: 1토큰당 커널 수 K, GPU 실제 계산 시간, 역산 d  (spec-decode 폴더에서 실행)
#   SD_DEVICE=cuda .venv/bin/python diag_k.py <저장폴더>   → <저장폴더>/diag_k.json
# W05 diag_cpu.py 와 같은 방법 (torch.profiler 의 LaunchKernel 횟수, CUDA 커널 시간 합). 모델은 8B·0.6B 만, 문맥은 ctx_en.
# nvidia-smi 를 같이 돌리면 약 10 ms 간섭이 있어서 (W05) SD 실측이 다 끝난 뒤에만 돌린다.
import json
import random
import statistics
import subprocess
import sys
import threading
from pathlib import Path

import torch

sys.path.insert(0, ".")
import lang  # noqa: E402
from bench import fwd_time  # noqa: E402
from sd import cut, step  # noqa: E402
from transformers import AutoTokenizer, DynamicCache  # noqa: E402

MODELS = {"Qwen3-8B": 36, "Qwen3-0.6B": 28}


class GpuSampler:
    def __init__(self):
        self.vals = []

    def __enter__(self):
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm", "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, text=True)
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()
        return self

    def _read(self):
        for line in self.p.stdout:
            try:
                self.vals.append(tuple(float(x) for x in line.strip().split(",")))
            except ValueError:
                pass

    def __exit__(self, *a):
        self.p.terminate()
        self.t.join(timeout=2)

    def mean(self):
        if not self.vals:
            return None, None
        return round(statistics.fmean(v[0] for v in self.vals), 1), round(statistics.fmean(v[1] for v in self.vals))


def profile_one(model, ctx):
    from torch.profiler import ProfilerActivity, profile
    cache = DynamicCache()
    step(model, cache, ctx)
    L = cache.get_seq_length()
    for _ in range(3):
        step(model, cache, ctx[-1:]); torch.cuda.synchronize(); cut(cache, L)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step(model, cache, ctx[-1:])
        torch.cuda.synchronize()
    cut(cache, L)
    ev = prof.key_averages()
    launches = sum(e.count for e in ev if "LaunchKernel" in e.key)
    dev = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in ev
              if getattr(e, "device_type", None) is not None and "CUDA" in str(e.device_type))
    return launches, dev / 1e3


def main():
    out = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained("models/Qwen3-8B")
    _, sents = lang.rows_with_prompts(out, tok)
    sid0 = sorted(random.Random(1).sample(sorted(sents), 20))[0]
    ctx = lang.encode(tok, lang.prompt("en", "ko", sents[sid0]["en"]))
    res = dict(ctx="ctx_en", ctx_len=len(ctx), torch_threads=torch.get_num_threads(), models={})
    for name, layers in MODELS.items():
        m = lang.load_model(f"models/{name}")
        fwd_time(m, ctx, 1, reps=3)
        with GpuSampler() as s:
            wall = fwd_time(m, ctx, 1, reps=40) * 1e3
        util, sm = s.mean()
        launches, gpu_ms = profile_one(m, ctx)
        res["models"][name] = dict(layers=layers, wall_ms=round(wall, 2), launches_per_fwd=launches, gpu_busy_ms=round(gpu_ms, 2),
                                   gpu_busy_ratio=round(gpu_ms / wall, 3), gpu_util=util, sm_mhz=sm,
                                   us_per_launch_wall=round(wall * 1e3 / launches, 1) if launches else None)
        print(f"{name:12s} 1토큰 {wall:6.2f} ms · 커널 {launches}회 · GPU 계산 {gpu_ms:.2f} ms ({gpu_ms / wall * 100:.0f}%) · "
              f"1토큰÷커널 {wall * 1e3 / max(launches, 1):.1f} µs · GPU 사용률 {util}% SM {sm} MHz", flush=True)
        del m
        torch.cuda.empty_cache()
    (out / "diag_k.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
