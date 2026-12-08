# RoboTune MVP

로봇 VLA 모델을 목표 GPU에 올릴 때 **단계별 프로파일링 → AI 성능 예측 → 설정 추천 → 실측 검증·갱신**을 한 루프로 돌리는 도구의 작동하는 MVP입니다.
EE599(AX 창업가를 위한 인공지능 기초) 모의창업 프로젝트의 CP1·CP2에서 정의한 RoboTune의 핵심 기능 네 가지를 실제 모델과 실제 GPU에서 구현하고 측정했습니다.

- 대상 모델: [`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero) (SmolVLA 450 M, LIBERO 미세조정본, Apache-2.0)
- 목표 GPU: NVIDIA RTX A6000 (개발 서버)
- 실측 데이터: 실행 설정 1,008개 전부, `data/smolvla-libero_rtx-a6000/measurements.jsonl`
- 결과: 표 전체는 [`results/RESULTS.md`](results/RESULTS.md), 실험별 상세는 [`results/EXPERIMENTS.md`](results/EXPERIMENTS.md)

## 기능과 구현

CP1 1-1 (5)에서 정한 해결 방식 네 가지와 이 저장소의 대응입니다.

| CP1 1-1 (5) 해결 방식 | 구현 | 실행 |
|---|---|---|
| I. 프로파일링: Vision·Prefill·Action 단계별 실행시간과 GPU 메모리 측정 | `src/robotune/adapters/smolvla.py` (단계별 실행), `profiler.py` (측정 프로토콜) | `robotune profile` |
| II. AI 성능 예측: 실측 데이터로 Gradient Boosting 회귀 학습, 미실행 설정의 지연·메모리 예측 | `predictor.py` (단계별 모델 + 불확실성) | `robotune bench`의 학습 곡선 |
| III. 후보 추천: 목표 지연·메모리·출력 품질을 만족할 가능성이 높은 설정부터 | `tuner.py` (`ModelGuided`), `session.py` | `robotune tune`, 웹 UI |
| IV. 실측 검증·갱신: 추천 설정을 실제로 실행해 재고, 결과를 학습 데이터에 추가 | `runner.py`·`worker.py` (별도 프로세스에서 실측), `store.py` | `robotune tune --mode live` |

CP1 1-3에서 차별점으로 잡은 세 가지도 그대로 구현 대상입니다.

1. 모델 구조를 바꾸지 않는 실행 설정만 다룹니다.
2. 지연을 단계별로 예측합니다.
3. p95 지연·메모리·출력 편차를 함께 제약으로 씁니다.

과제 공지와 CP1·CP2 문서는 `documents/`에 두고 저장소에는 올리지 않습니다.

## 결과 요약

RTX A6000에서 실행 설정 1,008개를 모두 실측하고(실패 0건), 그 표 위에서 예측과 탐색을 평가한 결과입니다.

| 확인한 것 | 결과 |
|---|---|
| 지연 개선 | 출력을 유지한 채(편차 0.0005) p95 지연 141.9 ms → 19.3 ms (7.3배), 메모리 1.28 → 0.96 GB |
| 예측 정확도 | 실측 32개로 학습하면 나머지 설정의 지연 오차 5.0 %, 메모리 오차 0.4 %. 단계 구분 없는 예측기는 같은 32개에서 18.9 %이고, 128개를 써야 5.6 % |
| 탐색 효율 | 목표 충족 설정을 처음 찾기까지의 실측 횟수 중앙값 8회. 하나씩 바꿔 보기 16회, 무작위 탐색 25회 (목표 8개 × 시드 20개, 기록 재생) |
| 탐색 소요 시간 | 컴파일 캐시가 없을 때 67–91초(하나씩 바꿔 보기 64–112초), 캐시가 있을 때 34–41초(45–74초). 목표별 중앙값 |
| GPU에서의 실제 루프 | 목표 두 개 모두 5–7번째 실측에서 충족, 12–13회 실측에 53–64초 (`results/live/`) |

<img src="results/figures/fig1_stage_breakdown.png" width="640" alt="설정별 단계별 지연">

<img src="results/figures/fig2_prediction_error.png" width="640" alt="실측 설정 수에 따른 지연 예측 오차">

<img src="results/figures/fig3_search_efficiency.png" width="640" alt="목표 충족 설정을 찾기까지의 실측 횟수">

- **시간은 횟수만큼 줄지 않습니다.** 컴파일 캐시가 없을 때(그 모델을 처음 튜닝할 때)는 목표 8개 중 7개에서 14–22 % 짧고, 가장 느슨한 목표(S1)에서는 12 % 더 걸립니다. 캐시가 있을 때(같은 모델을 다시 튜닝할 때)는 8개 모두에서 21–49 % 짧습니다. 시간의 대부분이 새 설정의 컴파일(설정당 중앙값 16초, 측정은 약 2초)인데, 컴파일이 필요한 설정을 여는 횟수가 두 방식에서 비슷하기 때문입니다(약 4.5번 대 5번, `scripts/check_new_setups.py`).
- **LeRobot 원본 호출(141.9 ms)과 RoboTune 기준 설정(105.3 ms)은 출력이 비트 단위로 같습니다.** 차이는 원본이 위치 임베딩(RoPE) 테이블을 추론 1회에 282번 다시 계산하는 데서 옵니다. RoboTune 실행기는 지시문당 한 번만 만듭니다(`scripts/check_stock_overhead.py`).

## 확장 실험: 더 큰 설정 공간과 작업 성공률

기본 실험은 조합이 1,008개뿐이고 실측 한 번이 약 2초라서, 하나씩 바꿔 보기와의 차이가 실측 8회에 그쳤습니다. 차이가 커질 것으로 본 두 조건, **조합이 훨씬 많은 경우**(①)와 **실측 한 번이 비싼 경우**(②)를 따로 실험했습니다. 두 공간 모두 전부 잴 수 없어서 탐색이 요청한 설정만 그때 실측했습니다. 추천기의 설정은 보고한 목표와 겹치지 않는 별도 목표에서 정했습니다.

목표를 충족하는 설정을 처음 찾기까지의 중앙값입니다. ②의 4.5회에는 우연이 섞여 있습니다(아래 ②).

| 실험 | 설정 공간 | 실측 한 번 | RoboTune | 하나씩 바꿔 보기 | 무작위 탐색 |
|---|---|---|---:|---:|---:|
| 기본 (위 결과) | 항목 6개, 1,008개 | 약 2초 | 8회 | 16회 | 25회 |
| ① 항목 10개 | 69,984개 | 약 2초 + 컴파일 | 10회 | 23회 | 돌리지 않음 |
| ② 작업 성공률 | 항목 7개, 5,040개 | 시뮬레이터 30 에피소드, 13–178초 | 4.5회, 3.5분 | 18.5회, 10.7분 | 14회, 11.5분 |

### ① 항목 10개, 69,984개 조합

`staged` 공간([실행 설정 공간](#실행-설정-공간))에서 기본 실험과 같은 목표 S1–S8, 시드 10개, 최대 60회로 비교했습니다. 두 방식이 요청한 설정은 1,035개(공간의 1.5 %)이고 실행 실패는 없었습니다.

| 목표 | RoboTune | 하나씩 바꿔 보기 |
|---|---:|---:|
| S1 20 Hz · 편차 ≤ 0.01 | 8 | 20 |
| S2 30 Hz · 편차 ≤ 0.03 | 8.5 | 19 |
| S3 30 Hz · 편차 ≤ 0.01 | 8.5 | 23.5 |
| S4 30 Hz · 1 GB · 편차 ≤ 0.01 | 10 | 23.5 |
| S5 40 Hz · 편차 ≤ 0.01 | 11 | 23.5 |
| S6 50 Hz · 편차 ≤ 0.03 | 11 | 22 |
| S7 50 Hz · 1 GB · 편차 ≤ 0.01 | 19.5 (10회 중 9회 성공) | 28.5 |
| S8 60 Hz · 1 GB · 편차 ≤ 0.03 | 13.5 | 24 |
| 전체 80회 | 10 | 23 |

- **차이가 실측 8회에서 13회로 벌어졌습니다.** 항목이 늘면 하나씩 바꿔 보기는 한 바퀴에 재야 하는 값이 늘고(16개 → 25개), RoboTune은 거의 그대로입니다. 새로 더한 항목들은 지연을 3–6 %만 바꾸는데, 하나씩 바꿔 보기는 그 값들도 모두 재 본 뒤에야 다음 항목으로 넘어갑니다.
- 80회 중 76회에서 RoboTune의 실측 횟수가 적었습니다. 4회는 더 많았고 그중 1회는 60회 안에 찾지 못했습니다. 하나씩 바꿔 보기는 80회 모두 찾았습니다.
- **소요 시간은 비교하지 않았습니다.** 시간 기록이 그 설정을 처음 쟀을 때의 컴파일 캐시 상태에 따라 달라서 방식 간 비교에 쓸 수 없습니다.

### ② 작업 성공률로 품질을 재는 경우

`loop` 공간(기본 여섯 항목에 **추론 한 번으로 실행하는 action 수** `n_action_steps`를 더한 5,040개)에서, 품질을 출력 편차 대신 LIBERO 시뮬레이터의 작업 성공률(30 에피소드)로 재고 지연 한도는 **반응 시간**(실행하는 action 수 × 50 ms + p95 지연)에 걸었습니다. 추론이 제어 주기(20 Hz, 50 ms)보다 오래 걸리면 그만큼 로봇이 멈춰 있어서 느린 설정의 불이익이 성공률에 반영됩니다([측정 방법](#측정-방법)). 기준 설정은 반응 시간 0.61초, 성공률 90 %입니다. 목표 4개 × 시드 5개, 최대 40회이고 무작위 탐색도 같은 조건에서 돌렸습니다. 평가한 설정은 269개(8,070 에피소드)입니다.

| 목표 | 충족 설정 비율(추정) | RoboTune | 하나씩 바꿔 보기 | 무작위 탐색 |
|---|---:|---:|---:|---:|
| L1 반응 0.55초 · 성공률 ≥ 90 % | 17 % | 4회, 3.5분 | 10회, 8.1분 | 5회, 3.7분 |
| L2 반응 0.30초 · 성공률 ≥ 90 % | 8 % | 4회, 3.5분 | 15회, 10.0분 | 12회, 9.9분 |
| L3 반응 0.30초 · 1 GB · 성공률 ≥ 90 % | 3 % | 4회, 3.5분 | 20회, 14.2분 | 30회, 20.3분 (5회 중 4회 성공) |
| L4 반응 0.20초 · 1 GB · 성공률 ≥ 80 % | 3 % | 5회, 3.7분 | 19회, 17.9분 | 30회, 25.6분 (5회 중 4회 성공) |
| 전체 20회 (평균 시간) | | 4.5회, 3.5분 (5.0분) | 18.5회, 10.7분 (12.2분) | 14회, 11.5분 (14.5분) |

충족 설정 비율은 무작위 탐색이 뽑은 설정 중 그 목표를 충족한 비율이라 조금 높게 잡힌 값입니다.

- **하나씩 바꿔 보기보다 실측 횟수는 20회 모두, 시간은 17회에서 적었습니다.**
- **느슨한 목표(L1)에서는 무작위 탐색과 차이가 없습니다.** 시드 5개 중 3개에서는 무작위 탐색이 더 빨랐습니다. 좁은 목표(L2–L4)의 15회에서는 모두 무작위 탐색보다 횟수도 시간도 적었고, 무작위 탐색은 L3와 L4에서 시드 하나씩 40회 안에 찾지 못했습니다.
- **"4회"에는 우연이 섞여 있습니다.** 20회 중 10회(시드 3개)는 예측 모델을 쓰기 전인 처음 네 번의 시험에서 나왔고, 이 초기 시험이 무작위보다 유리하지도 않습니다(`scripts/check_seed_trials.py`). 시드를 늘리면 중앙값은 4회보다 커질 것으로 봅니다. 예측 모델이 고른 시험에서 찾은 나머지 10회는 5–9번째(중앙값 6회)였고, 그중 8회는 같은 시드·목표의 무작위 탐색보다 적었습니다.
- **출력 편차 한도는 보수적입니다.** denoise 2 step 설정은 편차 0.05로 기본 실험의 한도(0.01–0.03)를 넘지만, 시뮬레이터에서는 평가한 17개 설정 모두 기준 설정과 같은 성공률(30회 중 27–28회)을 냈습니다. 그중 가장 빠른 설정의 p95 지연은 11.2 ms입니다(기준 105.3 ms). 해상도 384는 편차(0.71–0.73)와 성공률(0 %) 모두 탈락입니다.
- **느린 추론은 자주 다시 계획할 때 성공률을 깎습니다.** action을 3개씩 실행할 때 추론이 제어 주기 안에 끝나면 평균 90 %, 한 주기 밀리면 83 %, 두 주기 밀리면 63 %였습니다.

## 한계

위 결과가 말하지 않는 것입니다.

- 장치 한 대(RTX A6000, Jetson이 아님), 모델 한 종, 시뮬레이터 작업 묶음 하나(`libero_object`)의 결과입니다. 실제 로봇에서는 확인하지 않았습니다.
- 충족 설정이 흔한 목표에서는 무작위 탐색과 차이가 없습니다. 기본 실험의 S1·S2(충족 설정 7–10 %)에서는 무작위 탐색도 5.5–8회에 찾았고, 확장 실험 ②의 L1도 같습니다.
- 가끔 찾지 못합니다. 기본 실험의 S8에서 20회 중 2회, 확장 실험 ①에서 80회 중 1회를 예산 안에 찾지 못했습니다. 하나씩 바꿔 보기는 모든 실행에서 찾았고, 기본 실험에서 40회 안에 최적 설정까지 도달한 비율도 하나씩 바꿔 보기 100 %, RoboTune 96 %입니다.
- 실측 한 번이 쌀 때는 시간 이득이 작습니다(컴파일 캐시가 없을 때 14–22 %). 확장 실험 ①은 소요 시간을 비교하지 못했습니다.
- 확장 실험 ②는 시드가 5개뿐이고, "4.5회"에는 운이 섞여 있습니다.
- 기본 실험의 품질 기준인 출력 편차는 기준 출력과의 차이이지 작업 성공률이 아닙니다. 확장 실험 ②에서 보수적인 기준으로 확인됐습니다.

## 빠른 실행

```bash
uv sync                      # Python 3.12, PyTorch 2.8, LeRobot 0.7
cp .env.example .env         # 모델·컴파일 캐시 위치 (서버 경로에 맞게 수정)

# 1) GPU 없이: 미리 실측해 둔 1,008개 설정을 조회하며 튜닝 루프 실행 (기록 재생)
uv run robotune tune --latency 20 --memory 1.0 --quality 0.01
uv run robotune serve                      # 웹 UI, http://127.0.0.1:8765

# 2) GPU에서 실제로 실행하며 튜닝 (설정마다 별도 프로세스에서 적용·컴파일·측정)
uv run robotune profile                                    # 기준 설정의 단계별 프로파일
uv run robotune profile precision=fp16 compile=reduce-overhead
uv run robotune tune --mode live --latency 20 --memory 1.0 --quality 0.01 --budget 15
uv run robotune serve --mode live
```

`--latency` 대신 `--control-hz 30 --actions-per-inference 1`처럼 로봇의 제어 주기로 줄 수도 있습니다(추론당 실행하는 action 수 ÷ 제어 주파수 = 지연 한도).

## 실행 설정 공간

모델 가중치와 구조는 건드리지 않고 아래 여섯 항목만 바꿉니다. 조합은 6 × 2 × 2 × 3 × 2 × 7 = 1,008개입니다.

| 항목 | 값 (굵은 글씨 = LeRobot 기본과 같은 기준 설정) | 영향 |
|---|---|---|
| 연산 정밀도 `precision` | fp32, fp32_tf32, **mixed**(Vision FP32 + LLM·Action Expert BF16), mixed_tf32, bf16, fp16 | 지연, 메모리, 출력 |
| Attention 구현 `attn` | **eager**, sdpa (`scaled_dot_product_attention`) | 지연 |
| KV Cache 처리 `kv_cache` | **per_step**, precomputed (cross-attention용 prefix K/V 투영을 추론당 1회만) | 지연 |
| 컴파일 백엔드 `compile` | **none**, default (`torch.compile`), reduce-overhead (CUDA Graph) | 지연, 시도 비용(컴파일 수십 초) |
| 입력 해상도 `image_size` | **512**, 384 | 지연, 출력 |
| Denoise step 수 `num_steps` | **10**, 8, 6, 5, 4, 3, 2 | 지연, 출력 |

기준 설정의 출력은 LeRobot의 `SmolVLAPolicy` 원본 구현과 비트 단위로 같습니다(`tests/test_smolvla_gpu.py`).

확장 실험은 같은 어댑터의 다른 설정 공간을 씁니다(`smolvla_space(variant=...)`).

- `staged` (항목 10개, 6 × 2 × 2 × 3 × 3 × 3 × 2 × 2 × 3 × 9 = 69,984개): 컴파일을 `compile_vision`·`compile_prefill`·`compile_action`으로 나누고, `vision_batch`(카메라 영상을 하나씩 / 한꺼번에), `lang_pad`(지시문을 최대 길이로 / 실제 길이로), 해상도 448, denoise step 9·7을 더했습니다.
- `loop` (항목 7개, 1,008 × 5 = 5,040개): 기본 여섯 항목에 `n_action_steps`(**10**, 50, 25, 5, 3)를 더했습니다.

## 측정 방법

- **지연**: 설정마다 워밍업 뒤 end-to-end 30회(추론 끝에서 한 번만 GPU 동기화)의 p95. 단계별 시간은 따로 10회를 단계 경계마다 동기화해 잽니다. 연속한 두 구간의 중앙값이 3 % 안에서 일치할 때까지 다시 재서, 일시적인 흔들림이 설정의 값으로 기록되지 않게 했습니다.
- **메모리**: 추론 중 PyTorch 최대 할당량(`torch.cuda.max_memory_allocated`). 예약량과 드라이버 기준 프로세스 사용량도 함께 기록합니다.
- **출력 편차**: 실제 LIBERO 관측 8개(서로 다른 작업)와 고정된 초기 노이즈에서, FP32 기준 설정이 낸 action chunk와의 RMSE입니다. 단위는 정책의 정규화 action 공간(차원별 표준편차 1)입니다. 같은 설정에서 초기 노이즈만 바꾸면 RMSE가 약 0.07이므로, 0.01–0.03은 정책 자체의 흔들림보다 작은 변화입니다. **작업 성공률이 아니라 기준 출력과의 차이**라는 점에 유의하세요.
- **작업 성공률** (확장 실험 ②): LIBERO 시뮬레이터에서 그 설정으로 정책을 돌린 30 에피소드(`libero_object` 작업 10개 × 초기 상태 3개, 에피소드당 최대 280 step)의 성공 비율입니다. 초기 노이즈는 에피소드와 계획 순번마다 고정해 설정 간 비교가 같은 조건에서 이뤄지게 했습니다. 시뮬레이터에는 시계가 없으므로, 실측표의 p95 지연이 제어 주기(50 ms)를 넘는 만큼 로봇이 제자리에 머무는 step을 넣어 추론 시간을 반영했습니다(`src/robotune/closedloop.py`).
- **시도 비용**: 설정 적용, 컴파일(캐시 없을 때), 워밍업, 측정 시간을 따로 기록합니다. 탐색 비교의 "소요 시간"은 이 기록을 더한 값입니다. 확장 실험 ②에서는 시뮬레이터 평가 시간이 여기에 들어갑니다.
- **격리**: 각 설정은 별도 워커 프로세스에서 실행합니다. 컴파일 오류나 CUDA 오류가 나도 튜너는 죽지 않고 그 설정을 실패로 기록합니다.

## 예측 모델과 추천

- **예측기** (`predictor.py`): scikit-learn `GradientBoostingRegressor`. 지연을 한 숫자로 예측하지 않고 Vision, Prefill, Action(step당) 단계별로 예측한 뒤 `(vision + prefill + steps × action_step) × tail`로 합칩니다. 각 단계 모델에는 그 단계에 실제로 영향을 줄 수 있는 설정만 입력합니다(예: Vision 모델은 denoise step 수나 KV Cache 처리를 보지 않음). 그래서 그 단계 입장에서 같은 설정끼리는 실측값을 공유합니다. 실측이 6개 미만일 때는 로그-선형 주효과 모델(Ridge)로 시작합니다.
- **예측 불확실성**: 네 가지를 합칩니다. 부트스트랩 앙상블의 퍼짐, 교차검증 잔차, 학습 데이터에 한 번도 없던 설정 값에 대한 가산, 그리고 설정 항목이 서로 독립이라고 가정한 가법 모델(깊이 1 트리)과의 예측 차이입니다. 뒤의 두 항은 트리 모델이 본 적 없는 값이나 조합에서도 자신 있게 틀리는 것을 막습니다. 이 불확실성으로 "한도 이하일 확률"을 계산합니다.
- **추천** (`tuner.py`): 목표를 충족한 설정이 아직 없으면 충족 확률이 가장 높은 미측정 설정을, 생긴 뒤에는 `충족 확률 × 기대 개선`이 가장 큰 설정을 다음 실측 대상으로 고릅니다. 첫 측정은 항상 기준 설정이고, 이어지는 세 번은 아직 써 보지 않은 설정 값을 고루 덮는 설정입니다. 유망한 정도가 비슷한 후보들 사이에서는 시도 비용이 적은 쪽을 먼저 잽니다. 이번 실행에서 이미 준비한 설정은 컴파일 없이 바로 잴 수 있기 때문이며, 비용은 그 실행에서 관측한 시간으로 추정합니다.
- **비교 대상**: 무작위 탐색, 그리고 기준 설정에서 항목을 하나씩 바꿔 보며 가장 나은 값을 고정해 가는 방식(사람이 손으로 튜닝하는 순서).

## 결과 재현

### 기본 실험

```bash
uv run robotune sweep --stock          # 1,008개 설정 실측 (A6000에서 약 1시간, 중단 후 재개 가능)
uv run robotune repeat                 # 무작위 40개 재측정 (측정 재현성 추정)
uv run robotune bench --jobs 44        # 예측 정확도 학습 곡선 + 탐색 비교 (CPU, 44코어 병렬로 약 14분)
uv run robotune report                 # results/report.html, results/RESULTS.md, results/figures/*.png
```

`bench`의 기본값은 시드 20개, 최대 40회 실측이며 결과는 시드로 고정됩니다. `--jobs`는 속도에만 영향을 줍니다.

### 확장 실험

```bash
uv pip install hf-libero==0.1.5     # LIBERO 시뮬레이터 (②에만 필요). 자산과 ~/.libero/config.yaml 준비가 필요합니다
uv run python scripts/bench_on_demand.py --goals report --seeds 10     # ① GPU 약 3시간, 중단 후 재개 가능
uv run python scripts/bench_closed_loop.py --goals report --seeds 5    # ② GPU 약 2시간, 중단 후 재개 가능
uv run python scripts/bench_closed_loop.py --goals report --seeds 5 --strategies random   # ②의 무작위 탐색 대조군, GPU 약 2시간
uv run python scripts/bench_on_demand.py --summary                      # 저장된 실행 기록으로 표만 다시 출력
uv run python scripts/bench_closed_loop.py --summary
```

### 결과 설명을 확인하는 스크립트

```bash
uv run python scripts/check_stock_overhead.py       # 원본 호출과 기준 설정의 출력 일치, 연산 수 비교 (GPU)
uv run python scripts/check_new_setups.py           # 방식별로 새로 컴파일하는 설정 수 (CPU)
uv run python scripts/check_seed_trials.py --seeds 1000   # ②의 초기 시험과 무작위 세 번 비교 (GPU 불필요)
```

### 테스트

```bash
uv run pytest                                                  # 단위 테스트 (GPU 불필요)
ROBOTUNE_GPU_TESTS=1 uv run pytest tests/test_smolvla_gpu.py   # 실제 모델·GPU 검증
```

## 저장소 구조

```
src/robotune/
  cli.py                    robotune 명령 (sweep, measure, env, profile, tune, serve, bench, report, repeat)
  env.py                    .env 설정(캐시·작업 디렉터리)과 하드웨어·소프트웨어 정보
  space.py                  실행 설정 공간 (knob 정의, load/run 수준 구분)
  adapters/smolvla.py       SmolVLA 단계별 실행과 설정 적용 (정밀도, SDPA, KV 사전투영, 컴파일), 설정 공간 변형 basic·staged·loop
  adapters/toy.py           CPU에서 도는 초소형 모델 (테스트용, 결과 근거로 쓰지 않음)
  assets/libero_obs_v1.npz  평가 입력 (LIBERO 관측 8개)
  profiler.py               측정 프로토콜 (단계별·end-to-end 지연, 메모리, 출력 편차)
  worker.py / runner.py     설정별 실측을 별도 프로세스에서 수행, 전체 스윕
  store.py                  측정 기록 (JSONL)
  predictor.py              단계별 Gradient Boosting 예측기
  tuner.py / session.py     목표, 탐색 전략, 추천→실측→갱신 루프
  benchmark.py / analysis.py  기록 재생 벤치마크, 학습 곡선
  closedloop.py             시뮬레이터에서 작업 성공률 평가 (확장 실험 ②)
  report.py                 HTML·Markdown·PNG 결과물
  web/                      FastAPI 서버와 웹 UI
scripts/
  extract_libero_fixture.py 평가 입력(LIBERO 관측 8개) 추출
  bench_on_demand.py        확장 실험 ① (항목 10개 공간, 요청된 설정만 실측)
  bench_closed_loop.py      확장 실험 ② (작업 성공률 기준 탐색 비교)
  check_stock_overhead.py   원본 호출과 기준 설정의 출력 일치·연산 수 비교
  check_new_setups.py       방식별로 새로 컴파일하는 설정 수
  check_seed_trials.py      확장 실험 ②의 초기 시험이 무작위보다 유리한지 계산
data/
  smolvla-libero_rtx-a6000/         기본 실험 실측 1,008개 (measurements.jsonl, meta.json), live/ 실제 루프, repeats/ 재측정
  smolvla-libero_rtx-a6000-staged/  확장 실험 ① 실측과 실행 기록
  smolvla-libero_rtx-a6000-loop/    확장 실험 ② 평가와 실행 기록
results/                    RESULTS.md, EXPERIMENTS.md, report.html, figures/, live/ (실측 튜닝 기록), screens/ (UI 화면)
tests/                      단위 테스트 (GPU 테스트는 ROBOTUNE_GPU_TESTS=1일 때만 실행)
```

## 출처

- SmolVLA 및 LeRobot 0.7.0 (Hugging Face, Apache-2.0): 대상 모델과 원본 추론 구현
- `lerobot/libero` (Apache-2.0): 평가 입력으로 쓴 관측 8개와 시연 action (`src/robotune/assets/libero_obs_v1.npz`)
- scikit-learn: 예측 모델, PyTorch 2.8: 실행·컴파일 백엔드
- LIBERO 시뮬레이터(`hf-libero` 0.1.5, robosuite 1.4.0, MuJoCo 3.8.1)와 `lerobot/libero-assets`: 확장 실험 ②의 작업 성공률 평가
