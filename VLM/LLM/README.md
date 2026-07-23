# VLM 완전 이해 시리즈 — Part 5~8
## LLM 통합, Instruction Tuning, 추론(Inference)

> **이 문서는 이전 시리즈의 후속편입니다.**
>
> | 이전 문서 | 다룬 내용 |
> |---|---|
> | Part 1~4 (`ViT/README.md`) | CV 기초 → CNN → ViT → CLIP 정렬 + Projector |
>
> Part 1~4에서 "ViT가 이미지를 패치 토큰으로 바꾸고, Projector가 그걸 LLM 공간으로 옮긴다"까지 봤습니다.
> 이번 Part 5~8에서는 **그 토큰이 실제로 LLM 안에서 텍스트와 함께 어떻게 처리되어 답변이 되는지**를 다룹니다.

---

## 전체 파이프라인에서 지금 위치

```
이미지 입력
    │
    ▼
┌───────────────┐   ┌──────────────┐   ┌─────────────────────────────┐
│ Vision Encoder │ → │  Projector   │ → │   여기서부터가 이번 문서!    │
│   (ViT)        │   │  (MLP/QFormer)│   │   LLM Decoder 안에서        │
└───────────────┘   └──────────────┘   │   텍스트와 이미지 토큰이     │
      Part 1~4의 내용                    │   함께 처리되는 과정         │
                                        └─────────────────────────────┘
                                                    │
                                                    ▼
                                            "이 사진은 침수된 도로..."
                                              (자연어 답변 출력)
```

---

## 목차

- [Part 5. 멀티모달 시퀀스 구성](#part-5-멀티모달-시퀀스-구성)
- [Part 6. Causal Attention과 위치 인코딩 (M-RoPE)](#part-6-causal-attention과-위치-인코딩-m-rope)
- [Part 7. Instruction Tuning — 데이터 포맷과 Loss Masking](#part-7-instruction-tuning--데이터-포맷과-loss-masking)
- [Part 8. 추론(Inference) — Greedy Decoding과 KV Cache](#part-8-추론inference--greedy-decoding과-kv-cache)
- [코드 파일 안내](#코드-파일-안내)
- [학습 단계 전체 요약](#학습-단계-전체-요약)

---

## Part 5. 멀티모달 시퀀스 구성

### 5.1 왜 "시퀀스에 이미지를 끼워 넣는" 방식을 쓰는가

LLM(Decoder-only Transformer)은 원래 텍스트 토큰의 시퀀스만 처리하도록 만들어졌습니다.
VLM은 이 구조를 거의 그대로 재사용하기 위해, **이미지를 "특별한 토큰들의 집합"으로 취급**해서
텍스트 토큰 시퀀스 중간에 끼워 넣는 방식을 씁니다.

```
일반 LLM 입력:
  [<bos>] [나는] [오늘] [저녁을] [먹었다] [<eos>]

VLM 입력 (이미지 포함):
  [<bos>] [이] [<im_start>] [IMG][IMG][IMG][IMG] [<im_end>] [사진을] [설명해줘] [<eos>]
                              ↑
                    실제로는 이미지 임베딩 벡터가 여기 들어감
                    (토큰 ID가 아니라 연속적인 벡터값!)
```

### 5.2 `<image>` Placeholder 치환 메커니즘

토크나이저 단계에서는 `<image>`가 그냥 정수 ID(예: 999)로 인코딩됩니다.
실제 순전파 단계에서, 이 위치의 **텍스트 임베딩을 이미지 임베딩으로 통째로 바꿔치기**합니다.

```python
# 개념 요약 (전체 코드는 multimodal_transformer.py 참고)
text_embeds  = token_embedding_table(token_ids)      # (B, L, D)
image_positions = (token_ids == IMAGE_TOKEN_ID)      # 어디가 이미지 자리인지
text_embeds[image_positions] = image_embeds          # 실제 이미지 벡터로 치환
```

**모델별 이미지 토큰 개수:**

| 모델 | 이미지 1장당 토큰 수 | 방식 |
|------|-------------------|------|
| LLaVA-1.5 | 576개 (24×24) | MLP Projector, 패치 수 그대로 |
| BLIP-2 | 32개 (고정) | Q-Former로 압축 |
| Qwen2.5-VL | 가변 (해상도에 따라 동적) | 4→1 토큰 압축 + Native Resolution |

---

## Part 6. Causal Attention과 위치 인코딩 (M-RoPE)

### 6.1 Causal Masking — 이미지 토큰도 예외 없음

Decoder-only LLM의 핵심 제약은 **"미래를 보면 안 된다"**입니다.

```
Attention Mask (L=5 예시, 1=볼 수 있음, 0=마스킹):

        키(Key) 위치
        0  1  2  3  4
쿼리 0 [ 1  0  0  0  0 ]
쿼리 1 [ 1  1  0  0  0 ]
쿼리 2 [ 1  1  1  0  0 ]
쿼리 3 [ 1  1  1  1  0 ]
쿼리 4 [ 1  1  1  1  1 ]

수식: Mask[i,j] = 0 (허용) if j ≤ i, else -∞ (차단)
```

이미지 토큰이 시퀀스 중간에 있어도 이 규칙은 그대로 적용됩니다.
즉, 이미지 토큰 3번째는 이미지 토큰 1, 2번째까지만 보고, 그 뒤에 오는 텍스트는 볼 수 없습니다.
(단, 일부 모델은 이미지 토큰 구간 내부에 한해 양방향 Attention을 허용하는 변형을 쓰기도 합니다.)

### 6.2 위치 인코딩의 문제 — 이미지는 2D인데 시퀀스는 1D

일반 LLM의 위치 인코딩은 그냥 `0, 1, 2, 3, ...`처럼 순서만 나타냅니다.
그런데 이미지 패치는 원래 **2D 격자** 위에 있던 것을 억지로 1D로 펼친 것이기 때문에,
"이 패치가 원본 이미지에서 어디에 있었는지" 정보가 순서 정보만으로는 사라집니다.

### 6.3 M-RoPE (Multimodal Rotary Position Embedding) — Qwen2.5-VL의 해법

Qwen2.5-VL은 위치를 **(temporal, height, width) 3개 축**으로 나눠서 인코딩합니다.

```
텍스트 구간:  세 축 모두 같은 값으로 순서대로 증가 (일반 RoPE와 동일)
이미지 구간:  temporal=프레임 번호, height=행 위치, width=열 위치
             → (0,0,0), (0,0,1), (0,1,0), (0,1,1), ... 실제 격자 좌표 반영
다시 텍스트:  이미지 구간에서 사용한 최댓값 다음부터 이어서 증가
```

**실행 결과 예시** (`multimodal_transformer.py`, 텍스트 3 + 이미지 2×2 + 텍스트 4):

```
1D 위치:      [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
M-RoPE height: [0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8]
M-RoPE width:  [0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8]
```

이미지 구간(인덱스 3~6)의 height/width 값이 `(0,0) (0,1) (1,0) (1,1)` 격자를 그대로 반영하는 것을 볼 수 있습니다. 이 덕분에 모델이 "왼쪽 위 패치"와 "오른쪽 아래 패치"의 공간적 관계를 회전 위치 인코딩만으로 직접 알 수 있게 됩니다.

---

## Part 7. Instruction Tuning — 데이터 포맷과 Loss Masking

### 7.1 LLaVA 스타일 대화 데이터 포맷

```json
{
  "image": "warehouse_01.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\n이 창고 사진에서 위험 요소를 찾아줘"},
    {"from": "gpt",   "value": "지게차 근처에 안전선이 없고 상자가 통로를 막고 있습니다"}
  ]
}
```

전처리 단계에서 `<image>` 텍스트는 실제 이미지 토큰 개수만큼 확장됩니다:

```
"<image>"
   ↓ 확장
"<im_start> [IMG][IMG][IMG][IMG] <im_end>"
```

### 7.2 왜 "질문"이 아니라 "답변"만 학습하는가

모델에게 필요한 능력은 **"좋은 질문을 만드는 것"이 아니라 "질문에 좋은 답을 하는 것"**입니다.
따라서 Loss(손실)를 계산할 때, 사용자(human) 발화와 이미지 토큰 구간은 라벨을 `-100`(PyTorch의 `ignore_index` 기본값)으로 마스킹하고, 어시스턴트(gpt) 발화만 실제 라벨로 남겨둡니다.

```
위치 |  토큰       | 라벨    | 학습여부
-----|-------------|---------|--------
 0   | <bos>       | IGNORE  | 무시
 1   | <im_start>  | IGNORE  | 무시
 2-5 | [IMG]×4     | IGNORE  | 무시     ← 이미지 구간
 6   | <im_end>    | IGNORE  | 무시
 7   | 이          | IGNORE  | 무시     ← 사용자 질문 구간
 8   | 창고        | IGNORE  | 무시
...
13   | 지게차      | 12      | ✅ 학습  ← 어시스턴트 답변 구간부터 학습 시작
14   | 근처에      | 13      | ✅ 학습
...
21   | <eos>       | 1       | ✅ 학습
```

`instruction_tuning_demo.py`를 실행하면 이 마스킹이 토큰 단위로 정확히 어떻게 적용되는지 표로 확인할 수 있습니다.

### 7.3 멀티턴(Multi-turn) 대화에서도 규칙은 동일

```
[human] <image> 물 높이는 어느 정도야?     ← 무시
[gpt]   성인 무릎 높이 정도로 추정됩니다    ← 학습
[human] 차량은 안전해 보여                 ← 무시 (두 번째 human 발화도!)
[gpt]   아니요 차량 하부까지 물이...        ← 학습 (두 번째 gpt 발화도 학습)
```

턴이 몇 번을 반복하든 "human이면 무시, gpt면 학습"이라는 규칙만 일관되게 적용하면 됩니다.

### 7.4 배치 처리 — 패딩과 Attention Mask

대화마다 길이가 다르므로, 배치로 묶을 때는 가장 긴 샘플 기준으로 패딩합니다.

```
input_ids       : 짧은 샘플 뒤에 <pad> 토큰 추가
labels          : 짧은 샘플 뒤에 IGNORE_INDEX(-100) 추가 (패딩은 학습 안 함)
attention_mask  : 실제 토큰=1, 패딩=0 (Attention 계산에서 제외)
```

---

## Part 8. 추론(Inference) — Greedy Decoding과 KV Cache

### 8.1 Autoregressive 생성의 기본 흐름

학습된 모델로 실제 답변을 생성할 때는, 텍스트를 **한 토큰씩 순차적으로** 만들어냅니다.

```
1. "이미지 + 질문" 전체를 모델에 넣는다      (Prefill 단계)
2. 다음에 올 확률이 가장 높은 토큰을 고른다   (Greedy Decoding)
   → 또는 확률 분포에서 샘플링 (Temperature, Top-k, Top-p 등)
3. 그 토큰을 시퀀스에 추가하고 다시 1번으로   (반복)
4. <eos> 토큰이 나오거나 최대 길이에 도달하면 종료
```

### 8.2 KV Cache — 왜 매번 전체를 다시 계산하면 안 되는가

Self-Attention은 `Q · K^T`를 계산합니다. 토큰을 하나씩 생성할 때마다 전체 시퀀스를 처음부터 다시 계산하면, 이미 계산해둔 이전 토큰들의 Key/Value까지 매번 다시 만드는 셈이 되어 매우 비효율적입니다.

```
캐시 없이:  각 생성 스텝마다 전체 시퀀스(길이 L)를 처음부터 재계산 → O(L²) 총 연산량
캐시 사용:  이전 스텝의 K, V를 저장해두고, 새 토큰의 K, V만 계산해서 이어붙임 → O(L) 총 연산량
```

`multimodal_transformer.py`의 `generate()` 함수는 이 과정을 2단계로 나눠 구현합니다.

```
Prefill 단계: "이미지+질문" 전체를 한 번에 순전파 → 레이어별 K,V 캐시 생성
Decode 단계:  직전에 생성한 토큰 1개만 입력 → 캐시된 K,V에 이어붙여서 계산
```

### 8.3 Greedy vs Sampling

| 방식 | 설명 | 특징 |
|------|------|------|
| **Greedy** | 항상 확률이 가장 높은 토큰 선택 | 결정적(deterministic), 반복적인 답변이 나올 수 있음 |
| **Temperature Sampling** | 확률 분포를 뾰족하게/평평하게 조절 후 샘플링 | 창의성 조절 가능 |
| **Top-k / Top-p (Nucleus)** | 확률 상위 k개 또는 누적확률 p까지만 후보로 삼고 샘플링 | 품질과 다양성의 균형 |

실제 VLM 서비스(Qwen2.5-VL, GPT-4V 등)는 보통 Temperature + Top-p 조합을 사용합니다.

---

## 코드 파일 안내

### `multimodal_transformer.py`
- `inject_image_embeddings()` — `<image>` 위치를 실제 이미지 벡터로 치환
- `get_mrope_position_ids()` — Qwen2.5-VL 스타일 3D 위치 인코딩 구현
- `CausalSelfAttention` — Causal Mask + KV Cache 지원 Attention
- `SimpleMultimodalLLM` — 위 요소를 모두 조립한 Decoder-only 멀티모달 LLM
- `generate()` — Prefill + Decode 2단계 생성, 캐시 유무 속도 비교 포함

### `instruction_tuning_demo.py`
- `ToyTokenizer` — 실습용 간단 토크나이저
- `build_training_sample()` — 대화 → `(input_ids, labels)` 변환, Loss Masking 적용
- `visualize_masking()` — 토큰별로 학습 여부를 표로 시각화
- `collate_batch()` — 패딩 + Attention Mask 배치 처리
- `demo_loss_computation()` — `ignore_index=-100`이 실제로 동작하는 방식 검증

---

## 학습 단계 전체 요약

```
┌─────────────────────────────────────────────────────────────┐
│ Stage 1: Pretraining (시각-언어 정렬)                          │
│   Vision Encoder ❄️ Frozen | Projector 🔥 학습 | LLM ❄️ Frozen │
│   데이터: 대량의 (이미지, 캡션) 쌍                              │
├─────────────────────────────────────────────────────────────┤
│ Stage 2: Visual Instruction Tuning ← Part 7의 내용             │
│   Vision Encoder ❄️/🔥 | Projector 🔥 학습 | LLM 🔥 학습        │
│   데이터: (이미지, 대화) 쌍, Loss Masking 필수                   │
├─────────────────────────────────────────────────────────────┤
│ Stage 3: RLHF / DPO                                          │
│   전체 모델 🔥 미세조정                                         │
│   데이터: 사람이 평가한 응답 선호도 쌍                           │
├─────────────────────────────────────────────────────────────┤
│ Inference: 실제 서비스 ← Part 8의 내용                          │
│   KV Cache로 Prefill/Decode 분리, Greedy 또는 Sampling         │
└─────────────────────────────────────────────────────────────┘
```

---

## 참고 논문

| 논문 | 연도 | 관련 Part |
|------|------|----------|
| Vaswani et al., *Attention Is All You Need* | 2017 | Part 6 (Causal Attention) |
| Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* | 2021 | Part 6 (RoPE 원리) |
| Liu et al., *Visual Instruction Tuning* (LLaVA) | 2023 | Part 5, 7 |
| Li et al., *BLIP-2* | 2023 | Part 5 (Q-Former 압축) |
| Bai et al., *Qwen2.5-VL Technical Report* | 2025 | Part 6 (M-RoPE) |
| Pope et al., *Efficiently Scaling Transformer Inference* | 2022 | Part 8 (KV Cache) |
