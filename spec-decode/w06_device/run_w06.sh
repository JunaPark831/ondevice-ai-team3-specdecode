#!/usr/bin/env bash
# W06 · 모델은 그대로, 기기만 바꾸기 — CUDA 기기 1대 측정 (vast.ai)
#
# 사용 (인스턴스 안, tmux 안에서). 두 단계로 나눠 돌린다:
#   bash run_w06.sh prep      ① 준비 + 미니 측정(BW·d·r) + 예측 기록   → prediction.md 를 노션에 날짜와 함께 올린다
#   bash run_w06.sh measure   ② 실측: c·r, SD γ 1~8, K 진단, 요약, 결과 묶기
# 기기 이름은 자동으로 정한다 (예: 4090_7950X). 바꾸려면 DEVICE=4090_7950X bash run_w06.sh prep
# 중간에 끊겨도 같은 명령을 다시 실행하면 끝난 부분은 건너뛴다.
#
# 고정: Qwen3-8B / Qwen3-0.6B, bf16, en→ko, W04·W05와 같은 12문장, greedy, max_new 256, batch 1, eager,
#       torch 2.14.1, transformers 5.18.0, 코드 = W04 브랜치(w04-mps-measurements) + W05 CUDA 패치 (측정 로직 동일)
set -euo pipefail

PHASE=${1:-}
[ "$PHASE" = prep ] || [ "$PHASE" = measure ] || { echo "사용: bash run_w06.sh prep | measure"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-/workspace}
REPO_URL=https://github.com/JunaPark831/ondevice-ai-team3-specdecode.git
BRANCH=w04-mps-measurements
T0=$(date +%s)
quiet() { grep --line-buffered -v "Loading weights\|USDT" || true; }   # pipefail 에서 걸러진 줄이 없어도 멈추지 않게
step() { echo; echo "=================== [$1] $2  ($(date '+%H:%M:%S'), 시작 후 $(( ($(date +%s) - T0) / 60 ))분)"; }

for f in lang_cuda.patch gpu_env.py d_bench.py r_bench.py predict.py diag_k.py summarize_w06.py; do
  [ -f "$HERE/$f" ] || { echo "❌ $HERE/$f 가 없습니다. w06-device 폴더를 통째로 올렸는지 확인하세요."; exit 1; }
done

REPO=$WORK/ondevice-ai-team3-specdecode
SDDIR=$REPO/spec-decode
PY=$SDDIR/.venv/bin/python

# 기기 이름: GPU + CPU 모델 (같은 GPU라도 CPU가 다르면 다른 기기)
if [ -z "${DEVICE:-}" ]; then
  if [ -f "$WORK/.w06_device" ]; then
    DEVICE=$(cat "$WORK/.w06_device")
  else
    DEVICE=$(python3 - <<'EOF'
import re, subprocess
g = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.splitlines()[0]
g = re.sub(r"NVIDIA|GeForce|RTX|Tesla", "", g).split()
cpu = next((l.split(":", 1)[1] for l in subprocess.run("lscpu", shell=True, capture_output=True, text=True).stdout.splitlines()
            if l.startswith("Model name")), "cpu")
cpu = re.sub(r"\((R|TM)\)|@.*|\bCPU\b|Processor|\d+-Core", " ", cpu)
skip = {"Intel", "AMD", "Core", "Ryzen", "Xeon", "Gen", "Threadripper", "EPYC", "PRO", "Pro"}
c = [t for t in cpu.split() if t not in skip and not re.fullmatch(r"\d{1,2}|\d+(th|st|nd|rd)", t)]
print(re.sub(r"[^A-Za-z0-9.-]", "", "-".join(g)) + "_" + re.sub(r"[^A-Za-z0-9.-]", "", "-".join(c) or "cpu"))
EOF
)
  fi
fi
OUT_REL=results/w06_$DEVICE
OUT=$SDDIR/$OUT_REL
echo "기기 이름: $DEVICE   결과 폴더: $OUT"

# ───────────────────────────────────────────── ① prep
if [ "$PHASE" = prep ]; then
  step 1 "GPU 확인"
  nvidia-smi || { echo "❌ GPU가 안 보입니다. 다른 매물로 다시 빌리세요."; exit 1; }
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  if [ "${DRV%%.*}" -lt 580 ]; then
    echo "⚠️  드라이버 $DRV — torch 2.14.1(CUDA 13.0)은 드라이버 580 이상이 필요할 가능성이 큽니다. 3단계에서 멈추면 'Max CUDA 13.0 이상' 매물로."
  fi
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  [ "$MEM" -ge 23000 ] || { echo "❌ VRAM ${MEM} MiB — 8B + 0.6B bf16 (약 18 GB) 에는 24 GB 이상이 필요합니다."; exit 1; }
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "⚠️  GPU 에서 다른 프로세스가 돌고 있습니다. 측정이 오염될 수 있습니다:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  fi
  echo "$DEVICE" > "$WORK/.w06_device"

  step 2 "팀 저장소 받기 + lang.py CUDA 수정 적용 (W05와 같은 코드)"
  mkdir -p "$WORK" && cd "$WORK"
  [ -d "$REPO" ] || git clone -b "$BRANCH" "$REPO_URL"
  cd "$REPO"
  git log -1 --format='기준 커밋: %h %ad %s' --date=short
  if grep -q "^def device" spec-decode/lang.py; then echo "수정본 이미 적용됨"; else git apply "$HERE/lang_cuda.patch" && echo "lang.py 수정 적용 완료"; fi
  cd "$SDDIR"

  step 3 "파이썬 환경 (팀과 같은 버전)"
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null || pip install -q uv 2>/dev/null || pip install -q --break-system-packages uv 2>/dev/null \
    || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  [ -x .venv/bin/python ] || uv venv -p 3.12 .venv
  uv pip install --python .venv/bin/python -q -r requirements.txt huggingface_hub
  $PY - <<'EOF'
import torch, transformers
assert torch.cuda.is_available(), "❌ CUDA 안 됨 — 드라이버가 낮을 가능성. Max CUDA 13.0 이상 매물로 다시 빌리세요"
print("torch", torch.__version__, "CUDA", torch.version.cuda, "| transformers", transformers.__version__, "|", torch.cuda.get_device_name(0))
assert torch.__version__.startswith("2.14.1"), "torch 버전이 팀과 다릅니다"
assert transformers.__version__ == "5.18.0", "transformers 버전이 팀과 다릅니다 (4.x 는 KV 캐시 crop 이 달라 속도가 왜곡됨)"
EOF

  step 4 "모델 받기 (8B + 0.6B, 약 18GB) + 리비전·크기 기록"
  for m in Qwen3-8B Qwen3-0.6B; do .venv/bin/hf download "Qwen/$m" --local-dir "models/$m"; done
  mkdir -p "$OUT"
  $PY - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
from huggingface_hub import model_info
ms = ("Qwen3-8B", "Qwen3-0.6B")
Path(sys.argv[1], "model_revisions.json").write_text(json.dumps({m: model_info(f"Qwen/{m}").sha for m in ms}, indent=2))
b = {m: sum(p.stat().st_size for p in Path("models", m).glob("*.safetensors")) for m in ms}
Path(sys.argv[1], "model_bytes.json").write_text(json.dumps(b, indent=2))
print({m: f"{v / 1e9:.2f} GB" for m, v in b.items()})
EOF

  step 5 "기기 스펙 카드 + 실효 대역폭 BW (2 GiB 복사)"
  cp results/lang/gen.jsonl "$OUT/"   # costs/online 이 프롬프트를 여기서 읽는다
  lscpu > "$OUT/lscpu.txt"; cat /sys/fs/cgroup/cpu.max > "$OUT/cgroup_cpu_max.txt" 2>/dev/null || true
  [ -f "$OUT/env_card.json" ] || $PY "$HERE/gpu_env.py" "$OUT" | { grep -E '"(gpu_name|effective_bandwidth_GBps|cpu_visible_to_container)"' || true; }

  step 6 "sd.py 자기검증"
  $PY sd.py

  step 7 "d: 커널 1개 내보내는 시간"
  [ -f "$OUT/d_bench.json" ] || $PY "$HERE/d_bench.py" "$OUT" 2>&1 | tee "$OUT/d_bench.log"

  step 8 "r(k): target 만 올려서 k토큰 검증 비용 (draft 는 아직 안 올림)"
  [ -f "$OUT/r_only.json" ] || SD_DEVICE=cuda $PY "$HERE/r_bench.py" "$OUT" 2>&1 | quiet | tee "$OUT/r_bench.log"

  step 9 "예측 기록 (실측 전)"
  if [ -f "$OUT/prediction.json" ]; then cat "$OUT/prediction.md"; else DEVICE=$DEVICE $PY "$HERE/predict.py" "$OUT"; fi
  sha256sum "$OUT/prediction.json" | tee "$OUT/prediction.sha256"

  echo
  echo "✅ ① 끝 ($(( ($(date +%s) - T0) / 60 ))분). 다음:"
  echo "   1) 위 예측 표(= $OUT/prediction.md)를 노션에 날짜·sha256과 함께 올린다. 올린 뒤에는 고치지 않는다."
  echo "   2) bash $HERE/run_w06.sh measure"
  exit 0
fi

# ───────────────────────────────────────────── ② measure
[ -f "$OUT/prediction.json" ] || { echo "❌ 예측이 없습니다. 먼저 bash run_w06.sh prep 로 예측을 기록하세요."; exit 1; }
sha256sum -c "$OUT/prediction.sha256" || { echo "❌ prediction.json 이 예측 기록 뒤에 바뀌었습니다."; exit 1; }
cd "$SDDIR"

step 10 "실측 비용: 1토큰 시간(교수·조교) → c, r(k)  (lang.py costs, W05와 같은 방법)"
if [ -f "$OUT/costs_clean.json" ]; then echo "이미 있음 → 건너뜀"; else
  SD_DEVICE=cuda $PY lang.py costs --out "$OUT_REL" --drafts models/Qwen3-0.6B 2>&1 | quiet | tee "$OUT/costs.log"
fi

step 11 "실제 SD: en→ko, 0.6B, γ 1~8, 블록마다 vanilla 앞뒤 (드리프트 10% 초과 블록은 끝에서 다시)"
SD_DEVICE=cuda $PY lang.py online --out "$OUT_REL" --n-online 12 --tag w06_enko06 --drafts models/Qwen3-0.6B --dirs en-ko \
  --cfg Qwen3-0.6B:1:0 Qwen3-0.6B:2:0 Qwen3-0.6B:3:0 Qwen3-0.6B:4:0 Qwen3-0.6B:5:0 Qwen3-0.6B:6:0 Qwen3-0.6B:7:0 Qwen3-0.6B:8:0 \
  2>&1 | quiet | tee -a "$OUT/online_w06_enko06.log"
nvidia-smi -q -d PERFORMANCE,TEMPERATURE,CLOCK > "$OUT/gpu_state_after.txt" || true   # 발열로 클럭이 떨어졌는지

step 12 "진단 (SD 끝난 뒤 따로): 커널 수 K, GPU 계산 비율"
[ -f "$OUT/diag_k.json" ] || SD_DEVICE=cuda $PY "$HERE/diag_k.py" "$OUT" 2>&1 | quiet | tee "$OUT/diag_k.log"

step 13 "요약: 예측 vs 실측"
$PY "$HERE/summarize_w06.py" "$OUT" | tee "$OUT/summary_w06.md"

step 끝 "결과 묶기"
TAR="$HOME/result_w06_${DEVICE}_$(date +%m%d_%H%M).tar.gz"
tar czf "$TAR" --exclude gen.jsonl -C "$SDDIR/results" "w06_$DEVICE"
echo "결과 파일: $TAR"
echo "내 컴퓨터 터미널에서 받기:  scp -P <포트> root@<주소>:$TAR ."
echo "받은 뒤 vast.ai 콘솔에서 Stop 이 아니라 Delete 를 눌러야 디스크 요금이 멈춥니다."
echo "총 $(( ($(date +%s) - T0) / 60 ))분"
