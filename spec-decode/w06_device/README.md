# W06 기기 측정 키트 (CUDA 기기 1대 = 명령 2개)

모델·코드·데이터는 W04·W05와 같게 두고 기기만 바꿔 잰다. 순서는 W06 실험설계를 따른다:
**① 미니 측정(BW·d·r) → 예측 기록 → ② SD 실측 → 예측과 비교.**

| 파일 | 하는 일 | 단계 |
|---|---|---|
| `run_w06.sh` | 전부 자동. `prep` / `measure` 두 단계 | — |
| `lang_cuda.patch`, `gpu_env.py` | W05 그대로 (lang.py CUDA 수정, 스펙 카드 + BW 2 GiB 복사) | ① |
| `d_bench.py` | d: 작은 커널(bf16 [1,4096] add_) 5,000번 ÷ 횟수, 20회 median | ① |
| `r_bench.py` | r(k): target만 올려 k = 1~25 토큰 처리 시간 ÷ 1토큰 (draft는 안 올림) | ① |
| `predict.py` | 두 식을 함께 예측. v1 기존 식 T_step = max(K·d, B÷BW), v2 보정 식 T_step = max(K·d·2.16, B÷(BW·0.87)) → c → S(γ = 1~8) → 판정. `prediction.json/md` + sha256. v2 상수는 4090 · i7-12700K에서 정해 고정 (바꾸려면 v3) | ① |
| `diag_k.py` | 실측 뒤 진단: 커널 수 K, GPU 계산 비율 (nvidia-smi 간섭 때문에 SD 뒤에 따로) | ② |
| `summarize_w06.py` | 예측 vs 실측 표 (1토큰 시간·c, γ별 S, 판정·최적 γ·오차) | ② |

## 0. 매물 고르기 (cloud.vast.ai/create)

- GPU **RTX 4090** 1장 (24 GB), **On-Demand**, Reliability 99% 이상, Disk **60 GB 이상**
- **Max CUDA 13.0 이상** (torch 2.14.1 = CUDA 13.0)
- **CPU: 빠른 데스크톱 CPU** (예: Ryzen 7000/9000, Core i9-13900K/14900K). 이 기기의 역할은 "d가 작은 쪽"이다
- 가능하면 CPU가 `16/16`처럼 분자 = 분모인 **단독** 매물. 공유 매물이면 보고서에 적는다 (W05 5600X는 6/12 공유에서 비용이 16~24% 흔들렸다)

## 1. 올리고 ① 실행

```bash
scp -P <포트> -r w06-device root@<주소>:/workspace/
ssh -p <포트> root@<주소>
tmux new -s run
bash /workspace/w06-device/run_w06.sh prep
```

끝나면 화면에 예측 표가 나온다 (`results/w06_<기기>/prediction.md`).
**이 표를 sha256 앞 16자리와 함께 노션에 먼저 올린다. 올린 뒤에는 고치지 않는다.**
`predict.py`는 이미 있는 예측을 덮어쓰지 않고, `measure`는 해시가 바뀌었으면 멈춘다.

- α 기본값 0.615 = W04·W05 en→ko 0.6B 실측 평균 (γ2 ≈ 0.605, γ4 ≈ 0.625). 바꾸려면 `ALPHA=0.62 bash run_w06.sh prep` 처럼 하고, 바꾼 이유를 노션에 함께 적는다
- K = 2,038 / 1,590 (W05 CUDA 실측, 같은 torch·transformers면 기기와 무관). ②에서 다시 세서 확인한다
- r_bench는 화면에 r 비율만 찍는다. `r_only.json`의 절대 시간(ms)은 예측을 적기 전에 열어 보지 않는다

## 2. ② 실행

```bash
bash /workspace/w06-device/run_w06.sh measure
```

비용(c·r) → SD γ 1~8 (12문장, 블록마다 vanilla 앞뒤, 10% 넘게 흔들린 블록은 끝에서 한 번 더) → K 진단 → 요약 `summary_w06.md` → `result_w06_<기기>_*.tar.gz`

예상 시간 🔶: ① 설치·다운로드 20~40분 + 측정 약 5분, ② 15~30분.

## 3. 받기 → 삭제

스크립트 마지막에 나온 `scp` 명령으로 tar.gz를 받는다. 그다음 vast.ai 콘솔에서 **Delete** (Stop은 디스크 요금이 계속 나감).

## 주의

- **d의 정의**: 계획대로 "아주 작은 커널 반복"으로 잰 값이다. 실제 모델의 커널 1개에는 파이썬·HF 모듈 호출 비용이 더 붙는다. W05 3090·Xeon의 34 µs는 "1토큰 시간 ÷ 커널 수"로 역산한 값이라 정의가 다르다. 예측이 틀리면 이 차이가 1순위 후보이고, ②의 `diag_k`가 역산 d(1토큰÷K)를 같이 남긴다
- 중간에 끊기면 같은 명령을 다시 실행한다. 끝난 단계는 건너뛴다
- 기기 이름은 GPU + CPU로 자동으로 정한다 (예: `4090_7950X`). 바꾸려면 `DEVICE=...`를 두 단계 모두에 같게 준다
- 로컬 검증 범위: `predict.py`·`summarize_w06.py`만 W05 3090·Xeon 데이터(γ 2·4)로 돌려 계산·표·해시·덮어쓰기 거부가 동작하는 것을 확인했다. 이때 넣은 d 34 µs는 그 기기의 T_step ÷ K로 역산한 값이라 T_step이 맞는 건 당연하다 → 식이 맞다는 근거가 아니라 배관 점검이다. `d_bench.py`·`r_bench.py`·`diag_k.py`·`run_w06.sh` 전체는 GPU에서 아직 돌려 본 적이 없다
- 미니 측정이 흔들리면 `predict.py`가 예측을 쓰지 않고 멈춘다 (r 앞뒤 차이 > 10%, d 20회 최대/최소 > 1.5배). 안내대로 해당 json을 지우고 `prep`을 다시 돌린다
