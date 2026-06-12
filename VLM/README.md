# VLM (Vision Language Model) 완전 가이드

> **Computer Vision + Physical AI 개발자를 위한 VLM 심층 분석**  
> 이미지를 "보고" 텍스트로 이해하고 답하는 모델 — 현재 AI의 핵심 기술입니다.

---

## 목차

1. [VLM이란?](#1-vlm이란)
2. [VLM의 역사 & 진화](#2-vlm의-역사--진화)
3. [핵심 아키텍처](#3-핵심-아키텍처)
4. [학습 방법론](#4-학습-방법론)
5. [주요 VLM 모델 비교](#5-주요-vlm-모델-비교)
6. [실전 사용법 (코드)](#6-실전-사용법-코드)
7. [Fine-Tuning (파인튜닝)](#7-fine-tuning-파인튜닝)
8. [CV / Physical AI에서의 활용](#8-cv--physical-ai에서의-활용)
9. [평가 벤치마크](#9-평가-벤치마크)
10. [한계와 과제](#10-한계와-과제)
11. [학습 로드맵](#11-학습-로드맵)

---

## 1. VLM이란?

**VLM (Vision-Language Model)** 은 이미지(Vision)와 텍스트(Language)를 동시에 이해하고 처리하는 멀티모달 AI 모델입니다.

### 기존 AI와의 차이

| 구분 | 기존 CV 모델 | 기존 LLM | VLM |
|------|------------|---------|-----|
| 입력 | 이미지만 | 텍스트만 | 이미지 + 텍스트 |
| 출력 | 클래스/박스 | 텍스트 | 텍스트 (설명/답변/행동) |
| 추론 방식 | 패턴 인식 | 언어 이해 | 시각적 추론 + 언어 이해 |
| 예시 | YOLO, ResNet | GPT, LLaMA | GPT-4V, LLaVA, Qwen-VL |

### VLM이 할 수 있는 것

```
📌 이미지 캡셔닝 (Image Captioning)
  → "이 이미지를 설명해줘"

📌 시각적 질의응답 (VQA - Visual Question Answering)
  → "이 X-ray에서 비정상적인 부분은?"

📌 OCR + 문서 이해 (Document Understanding)
  → PDF, 표, 차트에서 정보 추출

📌 객체 그라운딩 (Visual Grounding)
  → "빨간 공이 어디에 있어?" → 바운딩 박스 반환

📌 비디오 이해 (Video Understanding)
  → "이 영상에서 무슨 일이 일어나고 있어?"

📌 로봇 제어 (VLA - Vision Language Action)
  → "빨간 물체를 집어서 파란 박스에 넣어" → 로봇 동작
```

---

## 2. VLM의 역사 & 진화

```
2021 ── CLIP (OpenAI)
        │  이미지-텍스트 대조 학습의 시작
        │  400M 이미지-텍스트 쌍으로 학습
        │  Zero-shot 분류의 혁명
        ▼
2022 ── Flamingo (DeepMind) / BLIP (Salesforce)
        │  LLM에 이미지를 연결하는 방식 제안
        │  Cross-Attention 브릿지 아키텍처
        ▼
2023 ── LLaVA / MiniGPT-4 / InstructBLIP
        │  GPT-4를 활용한 Visual Instruction Tuning
        │  오픈소스 VLM의 폭발적 성장
        │  BLIP-2: Q-Former 어댑터 도입
        ▼
2023 ── GPT-4V (OpenAI) / Gemini 1.0 (Google)
        │  상용 초거대 VLM 등장
        │  OCR, 차트, 수식 이해 수준 급등
        ▼
2024 ── LLaVA-1.5 / Qwen-VL / InternVL
        │  고해상도 입력 지원
        │  다중 이미지, 동영상 처리
        │  MLP 어댑터가 Q-Former를 대체하기 시작
        ▼
2025 ── Qwen2.5-VL / Gemma3 / Phi-4-Multimodal
        │  SigLIP2 인코더 채택 (Qwen3-VL, Gemma3)
        │  동영상 3D 패치 처리 (Qwen2.5-VL)
        │  추론(Reasoning) VLM 등장 (QVQ-72B)
        │  엣지 디바이스 최적화 (FastVLM - Apple)
        ▼
2026 ── VLA (Vision-Language-Action) 주류화
           로보틱스 + 자율주행에 VLM 직접 통합
```

---

## 3. 핵심 아키텍처

### 3.1 전체 구조 개요

VLM은 크게 **3가지 핵심 모듈**로 구성됩니다.

```
┌─────────────────────────────────────────────────────────┐
│                     VLM 전체 파이프라인                    │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  이미지 입력                                              │
│    │                                                     │
│    ▼                                                     │
│  ┌──────────────────┐                                    │
│  │  Vision Encoder  │  ← ViT, CLIP, SigLIP               │
│  │  (이미지 → 토큰)  │                                    │
│  └────────┬─────────┘                                    │
│           │  시각 토큰 (Visual Tokens)                    │
│           ▼                                              │
│  ┌──────────────────┐                                    │
│  │    Projector     │  ← MLP, Q-Former, Cross-Attention  │
│  │  (시각→언어 공간) │                                    │
│  └────────┬─────────┘                                    │
│           │  언어 공간으로 매핑된 시각 임베딩               │
│           ▼                                              │
│  텍스트 토큰 ──→ ┌──────────────────┐                    │
│                  │       LLM        │  ← LLaMA, Qwen,   │
│                  │  (이해 + 생성)   │     Gemma, Phi     │
│                  └────────┬─────────┘                    │
│                           │                              │
│                           ▼                              │
│                       텍스트 출력                         │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

---

### 3.2 Vision Encoder (시각 인코더)

이미지를 **패치(Patch) 단위**로 잘라 고차원 임베딩으로 변환합니다.

#### ViT (Vision Transformer) 작동 방식

```
원본 이미지 (224×224)
    │
    ▼
패치 분할 (16×16 = 196개 패치)
    │
    ▼
Linear Projection → 패치 임베딩 벡터
    │
    ▼
[CLS] 토큰 + 위치 인코딩 추가
    │
    ▼
Transformer Encoder (Multi-Head Self-Attention × N)
    │
    ▼
시각 특징 벡터 (Visual Feature Tokens)
```

#### 주요 Vision Encoder 비교

| 인코더 | 특징 | 사용 모델 |
|--------|------|----------|
| **CLIP ViT-L/14** | 텍스트-이미지 대조 학습 | LLaVA-1.5, MobileVLM |
| **SigLIP** | Sigmoid 기반 대조 학습, 더 효율적 | LLaVA-OneVision |
| **SigLIP 2** | 다국어 지원 + 고밀도 특징 | Qwen3-VL, Gemma3 |
| **InternViT-6B** | 60억 파라미터 초대형 ViT | InternVL |
| **FastViTHD** | 하이브리드 구조, 엣지 최적화 | FastVLM (Apple) |

---

### 3.3 Projector (브릿지 모듈)

Vision Encoder의 출력(시각 공간)을 LLM의 입력(언어 공간)으로 변환하는 핵심 모듈입니다.

#### 방법 1: Linear Projection / MLP (현재 주류)

```python
# LLaVA 방식
# 시각 토큰 → 2-layer MLP → 언어 공간 임베딩

visual_tokens = vision_encoder(image)      # [N, D_vision]
projected = mlp(visual_tokens)             # [N, D_llm]
# 텍스트 토큰과 concat 후 LLM 입력
input = concat([text_tokens, projected])
```

**장점**: 구조가 단순하고 빠름, 성능이 좋음  
**단점**: 토큰 수 조절이 어려움  
**사용 모델**: LLaVA-1.5, LLaMA 3.2-Vision, PaliGemma2, DeepSeek-VL

#### 방법 2: Q-Former (Querying Transformer)

```
Visual Tokens (이미지)
         │
         ▼
    Cross-Attention
    ┌─────────────┐
    │  Learnable  │ ← 학습 가능한 Query 벡터 (고정 개수)
    │  Queries    │   → 시각 정보를 압축하여 LLM에 전달
    └─────────────┘
         │
         ▼
    Query Output (32개 토큰으로 압축)
         │
         ▼
       LLM
```

**장점**: 시각 토큰 수를 고정 (계산 효율)  
**단점**: 정보 손실 가능성  
**사용 모델**: BLIP-2

#### 방법 3: 4→1 토큰 압축 MLP (Qwen 방식)

```
시각 토큰 그룹 [t1, t2, t3, t4] → concat → MLP → 단일 토큰
→ 75% 토큰 압축 효과
```

**사용 모델**: Qwen2.5-VL (MRoPE와 결합)

---

### 3.4 Positional Encoding (위치 인코딩)

#### 일반 텍스트: 1D RoPE

```
[token1, token2, token3, ...]
    ↑
 위치: 0, 1, 2, ...
```

#### VLM 이미지: 2D RoPE

```
이미지 패치에는 (행, 열) 2차원 위치 정보 필요
→ 공간적 관계를 LLM이 이해할 수 있도록 인코딩
```

#### VLM 비디오: 3D RoPE (MRoPE) — Qwen2.5-VL

```
비디오 프레임에는 (시간, 행, 열) 3차원 위치 정보
→ 시간적 + 공간적 관계를 동시에 인코딩
→ 동적 FPS 샘플링으로 영상 길이에 유연 대응
```

---

### 3.5 아키텍처 진화 계보

#### Era 1: Dual Encoder (2021~2022)

```
CLIP 방식
Image Encoder ─────────┐
                       ▼
                   공유 임베딩 공간 (코사인 유사도 계산)
                       ▲
Text  Encoder ─────────┘

→ 분류/검색에 강함, 텍스트 생성 불가
```

#### Era 2: Encoder-Decoder (2022~2023)

```
Flamingo / BLIP-2 방식
Image Encoder → Projector(Q-Former) → LLM Decoder
                                         │
                                         ▼
                                      텍스트 생성 가능
```

#### Era 3: LLM 기반 통합 (2023~현재 주류)

```
LLaVA / Qwen-VL 방식
Image Encoder → MLP → 텍스트 토큰과 합쳐서 → LLM
                                                │
                                                ▼
                                          대화형 응답
```

#### Era 4: 네이티브 멀티모달 (2025~)

```
단일 Transformer로 이미지+텍스트 처음부터 학습
→ 더 깊은 모달리티 통합
→ 이미지 생성까지 가능한 Unified 모델 방향
```

---

## 4. 학습 방법론

### 4.1 Stage 1: 대조 학습 (Contrastive Learning) — CLIP 방식

대규모 이미지-텍스트 쌍으로 **시각-언어 공간을 정렬**합니다.

```
학습 목표:
  매칭 쌍 (이미지, 설명)  → 임베딩 거리 최소화 ↑
  비매칭 쌍               → 임베딩 거리 최대화 ↓

배치 예시 (N=4):
  이미지:   [고양이 사진, 자동차 사진, 꽃 사진, 개 사진]
  텍스트:   ["고양이",    "자동차",    "꽃",    "개"   ]

  손실 (InfoNCE):
  L = -log( exp(sim(I_i, T_i)) / Σ exp(sim(I_i, T_j)) )
```

### 4.2 Stage 2: Pretraining (사전학습)

비전 인코더와 LLM을 연결하는 Projector를 학습합니다.

```
Vision Encoder  →  [동결 Frozen]
Projector       →  [학습 중]
LLM             →  [동결 Frozen]

데이터: 수백만 개의 이미지-캡션 쌍 (LAION, CC3M 등)
목적:  시각 토큰이 언어 공간에서 의미를 가지도록 정렬
```

### 4.3 Stage 3: Visual Instruction Tuning

GPT-4를 활용해 변환한 **대화형 데이터셋**으로 전체 모델을 파인튜닝합니다.

```python
# 학습 데이터 형식 (LLaVA 스타일)
{
    "conversations": [
        {
            "from": "human",
            "value": "<image>\n이 이미지에서 보이는 물체들을 나열해줘."
        },
        {
            "from": "gpt",
            "value": "이미지에는 나무 테이블, 노트북, 커피잔, 책 두 권이 보입니다."
        }
    ],
    "image": "image_001.jpg"
}
```

```
Vision Encoder  →  [동결 또는 일부 학습]
Projector       →  [학습 중]
LLM             →  [학습 중]

데이터: 시각 지시 데이터 (GPT-4V로 생성한 고품질 데이터)
목적:  사용자 지시를 따르는 멀티모달 어시스턴트 학습
```

### 4.4 Stage 4: RLHF / DPO (정렬 학습)

모델의 답변 품질을 사람의 선호도에 맞게 조정합니다.

```
Qwen2.5-VL 학습 파이프라인:

Stage 1: 이미지-텍스트 정렬 (짧은 시퀀스)
    │
    ▼
Stage 2: 멀티모달 사전학습 (더 긴 시퀀스)
    │
    ▼
Stage 3: Long-Context Pretraining (영상, 긴 문서)
    │
    ▼
Stage 4: SFT (Supervised Fine-Tuning)
    │
    ▼
Stage 5: RLHF / DPO (선호도 최적화)
```

### 4.5 학습 손실 함수 요약

| 손실 함수 | 사용 단계 | 목적 |
|---------|---------|------|
| InfoNCE / Contrastive | 사전학습 | 이미지-텍스트 공간 정렬 |
| Cross-Entropy | 지시 튜닝 | 다음 토큰 예측 |
| DPO Loss | RLHF | 좋은 응답 선택 |
| Masked LM | 일부 모델 | 마스킹된 토큰 예측 |

---

## 5. 주요 VLM 모델 비교

### 5.1 오픈소스 모델

| 모델 | 개발사 | 파라미터 | 비전 인코더 | LLM 백본 | 특징 |
|------|--------|---------|-----------|---------|------|
| **LLaVA-1.5** | UW/MS | 7B, 13B | CLIP ViT-L/336 | Vicuna | 간결한 구조, 연구용 기준선 |
| **LLaVA-OneVision** | ByteDance/NTU | 7B, 72B | SigLIP | Qwen2 | 단일·다중 이미지, 비디오 통합 |
| **Qwen2.5-VL** | Alibaba | 3B, 7B, 72B | Qwen-ViT | Qwen2.5 | OCR·문서 최강, 동영상 처리 우수 |
| **InternVL3** | Shanghai AI Lab | 1B~78B | InternViT-6B | InternLM | 대규모 ViT, 높은 정확도 |
| **Gemma3** | Google DeepMind | 4B~27B | SigLIP 2 | Gemma3 | 다국어, 경량화 최적 |
| **Phi-4-Multimodal** | Microsoft | 5.6B | 복수 인코더 | Phi-4-Mini | 텍스트·이미지·오디오 통합 |
| **LLaMA-3.2-Vision** | Meta | 11B, 90B | CLIP | LLaMA3.2 | Meta 생태계 통합 |
| **DeepSeek-VL2** | DeepSeek | 다양 | CLIP+MoE | DeepSeek | 동적 타일링 전략 |

### 5.2 클로즈드 소스 / 상용 모델

| 모델 | 개발사 | 특징 |
|------|--------|------|
| **GPT-4V / GPT-4o** | OpenAI | 최고 수준의 멀티모달 추론 |
| **Gemini 2.5 Pro** | Google | 긴 컨텍스트, 멀티모달 강력 |
| **Claude 3.x** | Anthropic | 안전성 + 문서 분석 우수 |

### 5.3 추론(Reasoning) 특화 VLM

| 모델 | 특징 |
|------|------|
| **QVQ-72B** (Qwen) | 최초의 오픈소스 멀티모달 추론 모델 |
| **LLaVA-CoT** | Chain-of-Thought 시각 추론 |
| **NVIDIA CR1** | 물리적 상식 + 구현화 추론 |

### 5.4 경량 / 엣지 모델

| 모델 | 크기 | 용도 |
|------|------|------|
| **Qwen2.5-VL-3B** | 3B | 모바일/엣지 추론 |
| **FastVLM** (Apple) | 다양 | iOS/macOS 온디바이스 |
| **MobileVLM** | 1.4B~3B | 모바일 최적화 |
| **MiniCPM-V** | 2B~8B | 경량 멀티모달 |

---

## 6. 실전 사용법 (코드)

### 6.1 환경 설정

```bash
# Python 환경 설정
conda create -n vlm python=3.10
conda activate vlm

# 기본 라이브러리
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate
pip install pillow requests

# Qwen2.5-VL 전용
pip install git+https://github.com/huggingface/transformers
pip install qwen-vl-utils

# vLLM (고속 서빙)
pip install vllm
```

---

### 6.2 CLIP — 이미지-텍스트 유사도

```python
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# 모델 로드
model     = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

# 이미지와 후보 텍스트
image  = Image.open("robot.jpg")
labels = ["a robot arm", "a cat", "a coffee mug", "a car"]

# 전처리
inputs = processor(
    text=labels,
    images=image,
    return_tensors="pt",
    padding=True
)

# 추론
with torch.no_grad():
    outputs    = model(**inputs)
    logits     = outputs.logits_per_image   # [1, 4]
    probs      = logits.softmax(dim=1)      # 확률로 변환

# 결과 출력
for label, prob in zip(labels, probs[0]):
    print(f"{label:30s}: {prob:.4f}")

# 출력 예시:
# a robot arm                   : 0.8823
# a cat                         : 0.0412
# a coffee mug                  : 0.0521
# a car                         : 0.0244
```

---

### 6.3 LLaVA — 이미지 질의응답

```python
import torch
from PIL import Image
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

# 모델 로드 (7B — GPU 14GB+ 필요)
model_id  = "llava-hf/llava-v1.6-mistral-7b-hf"
processor = LlavaNextProcessor.from_pretrained(model_id)
model     = LlavaNextForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

def ask_about_image(image_path: str, question: str) -> str:
    image = Image.open(image_path).convert("RGB")

    # 대화 형식
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        },
    ]

    # 프롬프트 생성
    prompt = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True
    )

    # 전처리
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)

    # 추론
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            temperature=0.0,
        )

    # 디코딩 (입력 부분 제거)
    generated = output[0][inputs["input_ids"].shape[1]:]
    return processor.decode(generated, skip_special_tokens=True)


# 사용 예시
answer = ask_about_image("scene.jpg", "이 이미지에서 보이는 모든 물체를 나열하고, 각각의 위치를 설명해줘.")
print(answer)
```

---

### 6.4 Qwen2.5-VL — 최신 고성능 VLM

```python
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# ──────────────────────────────────────────
# 모델 로드
# ──────────────────────────────────────────
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    # attn_implementation="flash_attention_2",  # FlashAttention2 사용 시
    device_map="auto",
)

processor = AutoProcessor.from_pretrained(
    model_id,
    min_pixels=256 * 28 * 28,    # 최소 토큰 수
    max_pixels=1280 * 28 * 28,   # 최대 토큰 수 (메모리 절약)
)

# ──────────────────────────────────────────
# 단일 이미지 질의응답
# ──────────────────────────────────────────
def qwen_vl_infer(image_path: str, question: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text",  "text": question},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=512)

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]


# ──────────────────────────────────────────
# 다중 이미지 비교
# ──────────────────────────────────────────
def compare_images(image1_path: str, image2_path: str, question: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image1_path},
                {"type": "image", "image": image2_path},
                {"type": "text",  "text": question},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs,
        padding=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=512)
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True
    )[0]


# ──────────────────────────────────────────
# 비디오 이해
# ──────────────────────────────────────────
def analyze_video(video_path: str, question: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type":   "video",
                    "video":  video_path,
                    "max_pixels": 360 * 420,
                    "fps":    1.0,       # 1fps로 샘플링
                },
                {"type": "text", "text": question},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=512)
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True
    )[0]


# ──────────────────────────────────────────
# 사용 예시
# ──────────────────────────────────────────
if __name__ == "__main__":
    # 단일 이미지
    result = qwen_vl_infer(
        "factory_floor.jpg",
        "이 공장 바닥에서 안전 위험 요소를 모두 찾아서 설명해줘."
    )
    print("=== 단일 이미지 ===")
    print(result)

    # 이미지 비교
    result = compare_images(
        "before.jpg", "after.jpg",
        "두 이미지의 차이점을 상세히 설명해줘."
    )
    print("\n=== 이미지 비교 ===")
    print(result)

    # 비디오 분석
    result = analyze_video(
        "robot_task.mp4",
        "로봇이 수행하고 있는 작업을 단계별로 설명해줘."
    )
    print("\n=== 비디오 분석 ===")
    print(result)
```

---

### 6.5 vLLM — 고속 서빙 (프로덕션용)

```python
from vllm import LLM, SamplingParams
from vllm.inputs.data import TokensPrompt
import base64
from pathlib import Path

# 서버 초기화 (GPU 메모리 효율적 사용)
llm = LLM(
    model="Qwen/Qwen2.5-VL-7B-Instruct",
    max_model_len=8192,
    gpu_memory_utilization=0.85,
    limit_mm_per_prompt={"image": 4},  # 한 번에 최대 4장
)

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=512,
)

# 이미지를 Base64로 인코딩
def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# 배치 추론 (여러 이미지 동시 처리)
def batch_infer(image_paths: list, questions: list) -> list:
    prompts = []
    for img_path, question in zip(image_paths, questions):
        b64 = encode_image(img_path)
        prompts.append({
            "prompt": f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n",
            "multi_modal_data": {"image": [f"data:image/jpeg;base64,{b64}"]},
        })

    outputs = llm.generate(prompts, sampling_params)
    return [o.outputs[0].text for o in outputs]


# REST API 서버로 배포 (vLLM 내장)
# vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000
```

---

### 6.6 OpenAI API 방식 (GPT-4V / 상용 모델)

```python
import base64
import httpx
from openai import OpenAI

client = OpenAI()  # OPENAI_API_KEY 환경변수 필요

def encode_image_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def gpt4v_analyze(image_path: str, prompt: str) -> str:
    base64_image = encode_image_base64(image_path)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                            "detail": "high",  # "low" | "high" | "auto"
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ],
        max_tokens=1024,
    )

    return response.choices[0].message.content

# 사용 예시
result = gpt4v_analyze(
    "circuit_board.jpg",
    "이 PCB 기판에서 불량이 의심되는 부분을 찾아 표시해줘."
)
print(result)
```

---

## 7. Fine-Tuning (파인튜닝)

### 7.1 언제 파인튜닝이 필요한가?

```
Zero-shot (파인튜닝 없음)으로 충분한 경우:
  ✅ 일반적인 이미지 설명
  ✅ 일상적인 VQA
  ✅ OCR, 문서 이해

파인튜닝이 필요한 경우:
  🔧 특수 도메인 (의료 영상, 위성 사진, 산업 검사)
  🔧 특수 출력 형식 (JSON, 특정 라벨 체계)
  🔧 특정 작업 최적화 (로봇 조작 지시 → 행동 코드)
  🔧 프라이빗 데이터 학습
```

### 7.2 LoRA를 활용한 효율적 파인튜닝

```python
import torch
from datasets import load_dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
    TrainingArguments,
)
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model

# ──────────────────────────────────────────
# 1. 모델 & 프로세서 로드
# ──────────────────────────────────────────
model_id  = "Qwen/Qwen2-VL-7B-Instruct"
model     = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
processor = Qwen2VLProcessor.from_pretrained(model_id)

# ──────────────────────────────────────────
# 2. LoRA 설정 (파라미터 효율적 파인튜닝)
# ──────────────────────────────────────────
lora_config = LoraConfig(
    r=16,                          # Rank (낮을수록 파라미터 적음)
    lora_alpha=32,                 # LoRA 스케일
    target_modules=[               # 어떤 레이어에 LoRA 적용할지
        "q_proj", "v_proj",
        "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# → trainable params: 42,991,616 / all: 7,615,616,000 (0.56%)

# ──────────────────────────────────────────
# 3. 데이터셋 준비
# ──────────────────────────────────────────
dataset = load_dataset("HuggingFaceM4/ChartQA", split="train[:1000]")

def format_sample(sample):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text",  "text": sample["query"]},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": sample["label"][0]}],
        },
    ]
    return {"messages": messages}

dataset = dataset.map(format_sample, remove_columns=dataset.column_names)

# ──────────────────────────────────────────
# 4. 학습
# ──────────────────────────────────────────
training_args = TrainingArguments(
    output_dir="./qwen2vl-chartqa-lora",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_ratio=0.1,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    report_to="tensorboard",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=processor.tokenizer,
)

trainer.train()

# ──────────────────────────────────────────
# 5. 저장 & 추론
# ──────────────────────────────────────────
model.save_pretrained("./qwen2vl-chartqa-lora")

# 추론 시 LoRA 가중치 병합
from peft import PeftModel
base_model = Qwen2VLForConditionalGeneration.from_pretrained(model_id)
model = PeftModel.from_pretrained(base_model, "./qwen2vl-chartqa-lora")
merged_model = model.merge_and_unload()  # LoRA 가중치를 기본 모델에 병합
```

---

## 8. CV / Physical AI에서의 활용

### 8.1 자율주행 (Autonomous Driving)

```
기존 방식:               VLM 방식:
  카메라 → CNN          카메라 → VLM
  → 객체 감지            → "전방 50m에 보행자가 횡단보도를
  → 규칙 기반 제어           건너고 있습니다. 속도를 줄이세요"
  → 한계: 코너 케이스     → 언어 추론 + 물리적 상식

활용 예시:
  - DriveVLM: VLM으로 장면 설명 → 계획 → 경로 생성
  - Talk2BEV: BEV(Bird's Eye View) 지도를 VLM으로 해석
  - 코너 케이스 처리: 동물, 특이한 장애물 등 희귀 상황 대응
```

### 8.2 로보틱스 (Robotics) — VLA

```
VLA (Vision-Language-Action) 패러다임:

입력: 카메라 이미지 + 자연어 지시
  예: "파란 컵을 집어서 세 번째 선반에 올려줘"

처리:
  Vision Encoder → 장면 이해
  Language → 작업 이해
  Action Head → 로봇 관절 각도, 그리퍼 제어값 생성

출력: 연속적인 로봇 제어 명령
  [joint_1: 0.3, joint_2: -0.5, ..., gripper: 0.8]

주요 모델:
  - RT-2 (Google): VLM 기반 범용 로봇 정책
  - OpenVLA: 오픈소스 VLA 모델
  - π0 (Physical Intelligence): 물리적 AI 로봇
```

### 8.3 산업 검사 (Industrial Inspection)

```python
# 불량 검출 파이프라인 예시
import torch
from PIL import Image

def inspect_product(image_path: str, product_spec: str) -> dict:
    """
    제품 사진을 VLM으로 분석하여 불량 여부 판단
    """
    prompt = f"""
    당신은 품질 검사 전문가입니다.
    제품 사양: {product_spec}

    이 제품 이미지를 분석하여 다음을 JSON 형식으로 답하세요:
    {{
        "defect_found": true/false,
        "defect_type": "스크래치/변형/오염/없음",
        "defect_location": "위치 설명",
        "confidence": 0.0~1.0,
        "action": "통과/재검/폐기"
    }}
    """

    # VLM 추론 (Qwen2.5-VL 또는 GPT-4V)
    result = qwen_vl_infer(image_path, prompt)

    import json
    return json.loads(result)

# 사용 예시
spec = "PCB 기판, 솔더 연결 상태 검사, 허용 오차 ±0.1mm"
inspection = inspect_product("pcb_001.jpg", spec)
print(inspection)
# → {"defect_found": true, "defect_type": "스크래치", ...}
```

### 8.4 의료 영상 분석

```
적용 분야:
  - 흉부 X-ray: 폐렴, 결핵, 종양 의심 부위 설명
  - MRI/CT: 이상 소견 위치와 크기 추정
  - 내시경: 병변 의심 부위 표시 및 설명
  - 피부과: 피부 병변 분류

주의사항:
  - 의료 VLM은 의사 보조 도구 (최종 판단 = 의사)
  - FDA 승인 필요 (2025년 기준 80개 이상 승인)
  - 도메인 파인튜닝 필수 (일반 VLM은 의료 성능 제한적)

특화 모델:
  - MedGemma (Google): 의료 이미지 특화
  - LLaVA-Med: 의학 지시 튜닝
  - HuatuoGPT-Vision: 중국어 의료 VLM
```

### 8.5 원격 탐지 (Remote Sensing)

```
위성/드론 이미지 분석:
  - 토지 이용 변화 감지
  - 재난 피해 평가
  - 농작물 상태 모니터링
  - 건설 현장 진행 상황 추적

"이 위성 이미지에서 홍수 피해 지역을 
 빨간색으로 표시하고 피해 규모를 추정해줘"
```

---

## 9. 평가 벤치마크

### 9.1 주요 벤치마크

| 벤치마크 | 측정 능력 | 설명 |
|---------|---------|------|
| **MMBench** | 다중 능력 종합 | 60개 이상의 능력 평가 |
| **MMMU** | 대학 수준 멀티모달 추론 | 전문 지식 + 이미지 이해 |
| **VQAv2** | 시각 질의응답 | 이미지 기반 질문 정확도 |
| **TextVQA** | 이미지 내 텍스트 읽기 | OCR + 이해 |
| **ChartQA** | 차트/그래프 이해 | 데이터 시각화 해석 |
| **DocVQA** | 문서 이해 | PDF, 폼, 보고서 분석 |
| **Video-MME** | 비디오 이해 | 영상 질의응답 |
| **SEED-Bench** | 종합 멀티모달 | 9개 차원 평가 |
| **WildVision Arena** | 실사용 성능 | 사용자 선호도 기반 |

### 9.2 2025년 기준 성능 순위 (참고)

```
MMMU 기준 (대략적 수치, 계속 변동):

상용 모델:
  GPT-4o          : ~69%
  Gemini 2.5 Pro  : ~72%
  Claude Opus 4.6 : ~65%

오픈소스:
  Qwen2.5-VL-72B  : ~65%
  InternVL3-78B   : ~63%
  LLaVA-OneVision : ~58%
  Qwen2.5-VL-7B   : ~58%
  LLaVA-1.5-13B   : ~36%
```

---

## 10. 한계와 과제

### 10.1 현재 주요 한계

```
1. 환각 (Hallucination)
   → 이미지에 없는 물체를 "있다"고 답하는 현상
   → 특히 작은 물체, 텍스트, 세부 정보에서 빈발

2. 공간 추론 부족
   → "왼쪽 물체가 오른쪽 물체보다 크다"는 판단 어려움
   → 3D 공간 관계 이해 제한적

3. 정밀 시각 그라운딩
   → 특정 픽셀 좌표를 정확히 지정하는 능력 제한

4. 비디오 이해
   → 긴 영상의 시간적 일관성 유지 어려움
   → 처리 속도 vs 정확도 트레이드오프

5. 계산 비용
   → 고해상도 이미지 = 많은 토큰 = 느린 추론
   → 엣지 디바이스 배포 어려움

6. 도메인 특화 지식 부족
   → 의료, 법률, 산업 등 전문 도메인에서 한계
   → 파인튜닝 필요
```

### 10.2 해결 방향

| 문제 | 해결 접근 |
|------|---------|
| 환각 | RLHF 강화, 사실 검증 학습 데이터 |
| 공간 추론 | 3D 포인트 클라우드 통합 (VLM + LiDAR) |
| 계산 비용 | 토큰 압축 (4→1), 양자화 (INT4/INT8) |
| 엣지 배포 | FastVLM, MobileVLM 등 경량 모델 |
| 도메인 특화 | LoRA 파인튜닝, RAG (검색 증강) |

---

## 11. 학습 로드맵

### 단계별 학습 계획

```
Phase 1 — 기초 이론 (2~3주)
├── Transformer 아키텍처 이해
│   (Attention, Multi-Head, Positional Encoding)
├── ViT (Vision Transformer) 논문 읽기
├── CLIP 논문 읽기 (Learning Transferable Visual Models)
└── PyTorch 기초

Phase 2 — 핵심 모델 파악 (3~4주)
├── BLIP-2 / LLaVA 논문 + 코드
├── Hugging Face Transformers로 추론 실습
├── OpenCV + VLM 연동 실습
└── 간단한 VQA 파이프라인 구축

Phase 3 — 실전 활용 (4~6주)
├── Qwen2.5-VL 실습 (이미지/비디오)
├── LoRA 파인튜닝 실습 (커스텀 데이터셋)
├── vLLM 서빙 구축
└── Computer Vision 태스크에 통합

Phase 4 — 심화 (계속)
├── VLA (Vision-Language-Action) 이해
├── ROS2 + VLM 통합 (Physical AI)
├── 멀티모달 RAG 시스템
└── 논문 리뷰 & 최신 트렌드 팔로우
```

### 필수 논문 목록

| 논문 | 핵심 기여 |
|------|---------|
| **Attention Is All You Need** (2017) | Transformer 기초 |
| **An Image is Worth 16x16 Words** (2020) | ViT 기초 |
| **CLIP** (2021) | 시각-언어 대조 학습 |
| **BLIP-2** (2023) | Q-Former 어댑터 |
| **LLaVA** (2023) | Visual Instruction Tuning |
| **LLaVA-1.5** (2023) | MLP 어댑터 + 개선 |
| **Qwen-VL** (2023) | 상용 수준 오픈소스 VLM |
| **Qwen2.5-VL** (2025) | 최신 아키텍처 트렌드 |

### 추천 리소스

| 구분 | 자료 | 링크 |
|------|------|------|
| **실습** | Hugging Face VLM 튜토리얼 | huggingface.co/learn |
| **최신 모델** | Hugging Face Model Hub | huggingface.co/models |
| **논문 추적** | VLM Overview GitHub | github.com/zli12321/Vision-Language-Models-Overview |
| **벤치마크** | Open VLM Leaderboard | huggingface.co/spaces/opencompass/open_vlm_leaderboard |
| **강의** | Andrej Karpathy - Neural Networks (YouTube) | 기초부터 차근차근 |
| **코드** | nanoVLM (HuggingFace) | 가장 간단한 VLM 구현 |

---

> **마지막으로**  
> VLM은 Computer Vision과 Physical AI의 판도를 바꾸고 있습니다.  
> "이미지를 보고 언어로 이해한다"는 능력은  
> 로봇이 사람의 지시를 이해하고, 자율주행차가 장면을 해석하며,  
> 의사 보조 시스템이 영상을 판독하는 모든 곳에 적용됩니다.  
> C++ 기초를 다진 후, PyTorch → VLM 추론 → 파인튜닝 → VLA 순서로  
> 차근차근 쌓아가면 강력한 무기가 됩니다. 🚀
