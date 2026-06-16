# Computer Vision 완전 가이드
## CNN → ViT → VLM 로드맵

> **목표**: 고전 CV부터 딥러닝, ViT, VLM까지  
> 수식과 코드로 이해하는 Computer Vision 심화 가이드

---

## 목차

### Part 1. Computer Vision 기초
- [1.1 이미지란 무엇인가](#11-이미지란-무엇인가)
- [1.2 색공간 (Color Space)](#12-색공간-color-space)
- [1.3 컨볼루션과 필터링](#13-컨볼루션과-필터링)
- [1.4 엣지 & 특징 검출](#14-엣지--특징-검출)

### Part 2. CNN (Convolutional Neural Network)
- [2.1 왜 CNN인가 — FC의 한계](#21-왜-cnn인가--fc의-한계)
- [2.2 핵심 연산: Conv → BN → ReLU → Pool](#22-핵심-연산-conv--bn--relu--pool)
- [2.3 대표 아키텍처: LeNet → ResNet](#23-대표-아키텍처-lenet--resnet)
- [2.4 Object Detection: YOLO 계열](#24-object-detection-yolo-계열)
- [2.5 Semantic Segmentation](#25-semantic-segmentation)

### Part 3. ViT (Vision Transformer)
- [3.1 왜 Transformer를 Vision에 쓰는가](#31-왜-transformer를-vision에-쓰는가)
- [3.2 Patch Embedding](#32-patch-embedding)
- [3.3 Multi-Head Self-Attention (수식)](#33-multi-head-self-attention-수식)
- [3.4 ViT 전체 아키텍처](#34-vit-전체-아키텍처)
- [3.5 CNN vs ViT 비교](#35-cnn-vs-vit-비교)

### Part 4. VLM 연결 (Vision → Language)
- [4.1 CLIP: 시각-언어 정렬](#41-clip-시각-언어-정렬)
- [4.2 VLM의 Vision Encoder로서의 ViT](#42-vlm의-vision-encoder로서의-vit)
- [4.3 Projector (MLP / Q-Former)](#43-projector-mlp--q-former)

### Part 5. 코드 파일 안내
- [cv_basics.py](#cvbasicspy) — OpenCV 기초
- [cnn_from_scratch.py](#cnnfromscratchpy) — CNN 직접 구현
- [vit_from_scratch.py](#vitfromscratchpy) — ViT 직접 구현
- [vlm_pipeline.py](#vlmpipelinepy) — VLM 파이프라인

---

## Part 1. Computer Vision 기초

### 1.1 이미지란 무엇인가

디지털 이미지는 **픽셀(Pixel)의 2D 배열**입니다.

```
흑백(Grayscale) 이미지:  shape = (H, W)       — 각 픽셀: 0~255
컬러(RGB) 이미지:        shape = (H, W, 3)    — 각 채널: 0~255
배치(Batch) 입력:        shape = (N, C, H, W) — PyTorch 기본 형식
```

**픽셀값의 의미:**

| 값 | 의미 |
|----|------|
| 0 | 완전 검정 |
| 128 | 중간 회색 |
| 255 | 완전 흰색 |

**딥러닝 전처리 정규화:**
```
정규화된 픽셀값 = (원본값 / 255.0 - mean) / std

ImageNet 기준:
  mean = [0.485, 0.456, 0.406]
  std  = [0.229, 0.224, 0.225]
```

---

### 1.2 색공간 (Color Space)

| 색공간 | 구성 | 주요 용도 |
|--------|------|----------|
| **RGB** | Red, Green, Blue | 딥러닝 입력, 화면 표시 |
| **BGR** | Blue, Green, Red | OpenCV 기본 (주의!) |
| **HSV** | Hue, Saturation, Value | 색상 기반 필터링, 색상 범위 지정 |
| **Grayscale** | 밝기 1채널 | 엣지 검출, 고전 CV |
| **YCbCr** | 밝기 + 색차 | 영상 압축(JPEG), 방송 |
| **Lab** | 밝기 + a + b | 색상 거리 계산, 색상 전이 |

**BGR ↔ HSV 변환 수식:**
```
V = max(R, G, B)
S = (V - min(R,G,B)) / V         (V ≠ 0)
H = 색상각 (0~360°)
```

---

### 1.3 컨볼루션과 필터링

**이산 2D 컨볼루션 수식:**

```
(I * K)[i, j] = Σ_m Σ_n  I[i+m, j+n] · K[m, n]

I : 입력 이미지
K : 커널(필터)
* : 컨볼루션 연산자
```

**출력 크기 계산:**
```
H_out = (H_in - K_h + 2P) / S + 1
W_out = (W_in - K_w + 2P) / S + 1

K : 커널 크기, P : 패딩, S : 스트라이드
```

**주요 필터 커널:**

```
가우시안 블러 (3×3, σ≈0.85):        샤프닝:              소벨 X축:
1/16 × [1 2 1]                      [ 0 -1  0]           [-1  0  1]
        [2 4 2]                      [-1  5 -1]           [-2  0  2]
        [1 2 1]                      [ 0 -1  0]           [-1  0  1]
```

---

### 1.4 엣지 & 특징 검출

**소벨 연산자 (Gradient 계산):**
```
G_x = 이미지와 Sobel_x 컨볼루션
G_y = 이미지와 Sobel_y 컨볼루션

크기(Magnitude) = √(G_x² + G_y²)
방향(Direction) = arctan(G_y / G_x)
```

**Canny 엣지 검출 5단계:**
```
1. 가우시안 블러    → 노이즈 제거
2. 소벨 필터        → 그라디언트 계산
3. NMS              → 로컬 최댓값만 남김 (엣지 얇게)
4. 이중 임계값       → 강한/약한 엣지 분류
5. 히스테리시스      → 강한 엣지에 연결된 약한 엣지만 보존
```

---

## Part 2. CNN (Convolutional Neural Network)

### 2.1 왜 CNN인가 — FC의 한계

224×224 RGB 이미지를 Fully Connected로 처리하면:

```
입력 뉴런 수 = 224 × 224 × 3 = 150,528개
은닉층 1024개 뉴런이라면:
파라미터 수 = 150,528 × 1024 = 154,139,648 (1.5억개)
→ 과적합, 메모리 폭발, 위치 불변성 없음
```

CNN의 해결책:
```
1. 파라미터 공유  — 같은 커널이 이미지 전체를 슬라이딩
2. 지역 연결      — 각 뉴런은 주변 픽셀만 연결
3. 계층적 표현   — 낮은 층: 엣지/질감, 높은 층: 객체/의미
```

---

### 2.2 핵심 연산: Conv → BN → ReLU → Pool

**① Conv2D:**
```
출력 채널 수 = 필터 개수
각 필터가 독립적인 특징 맵 생성

예: 입력 (N, 3, 224, 224), 필터 64개 (3×3)
→ 출력 (N, 64, 224, 224)
파라미터 = 64 × 3 × 3 × 3 + 64(bias) = 1,792개
```

**② Batch Normalization:**
```
μ_B = (1/m) Σ x_i          (배치 평균)
σ²_B = (1/m) Σ (x_i - μ_B)²  (배치 분산)
x̂_i = (x_i - μ_B) / √(σ²_B + ε)   (정규화)
y_i = γ · x̂_i + β          (스케일 & 시프트)

효과: 학습 안정화, 높은 학습률 사용 가능, 드롭아웃 대체
```

**③ ReLU:**
```
ReLU(x) = max(0, x)

변형:
  Leaky ReLU: max(αx, x), α=0.01
  GeLU: x · Φ(x)  ← Transformer에서 많이 사용
  SiLU: x · σ(x)  ← YOLOv8, 현대 모델에서 사용
```

**④ Max Pooling:**
```
2×2 MaxPool, stride=2:
입력 (N, C, H, W) → 출력 (N, C, H/2, W/2)
→ 공간 크기 절반, 파라미터 없음, 위치 불변성 부여
```

---

### 2.3 대표 아키텍처: LeNet → ResNet

```
LeNet-5 (1998)
  Conv(6) → Pool → Conv(16) → Pool → FC → FC → FC
  → 손글씨 인식 (MNIST), 최초의 실용 CNN

AlexNet (2012, ImageNet 우승)
  Conv(96) → Pool → Conv(256) → ... → FC(4096) → FC(1000)
  → ReLU, Dropout, GPU 학습 도입

VGGNet (2014)
  3×3 Conv만 사용, 깊이 증가 (16/19층)
  → 단순하고 이해하기 쉬운 구조

ResNet (2015, ImageNet 우승)
  → Residual Connection으로 100층+ 학습 가능
```

**ResNet의 핵심 — Residual Block:**
```
일반 블록:  x → Conv → BN → ReLU → Conv → BN → y
ResNet:     x → Conv → BN → ReLU → Conv → BN → (+x) → ReLU → y
                                                   ↑
                                               Skip Connection

역전파 수식:
∂L/∂x = ∂L/∂y · (∂F(x)/∂x + 1)
→ 기울기 소실(Vanishing Gradient) 방지!
→ 1이 항상 더해지므로 기울기가 0이 되지 않음
```

---

### 2.4 Object Detection: YOLO 계열

```
YOLO 핵심 아이디어:
  이미지를 S×S 그리드로 나누고
  각 셀에서 B개의 바운딩 박스 + 클래스 확률 동시 예측

출력 텐서: (N, S, S, B × 5 + C)
  B×5: [x, y, w, h, confidence] × B개 박스
  C: 클래스 수

YOLO 손실 함수:
L = λ_coord · Σ_obj [∂²_x + ∂²_y + (√ŵ-√w)² + (√ĥ-√h)²]
  + Σ_obj (C_hat - C)²
  + λ_noobj · Σ_noobj (C_hat - C)²
  + Σ_obj Σ_c (p̂(c) - p(c))²
```

**YOLOv 계보:**
| 버전 | 연도 | 핵심 개선 |
|------|------|----------|
| YOLOv1 | 2016 | 최초 단일 패스 감지 |
| YOLOv3 | 2018 | 다중 스케일 예측, Darknet53 |
| YOLOv5 | 2020 | PyTorch, Anchor 자동 학습 |
| YOLOv8 | 2023 | Anchor-Free, C2f 블록 |
| YOLOv11 | 2024 | 효율성 + 정확도 균형 |

---

### 2.5 Semantic Segmentation

```
FCN (Fully Convolutional Network):
  인코더: 점점 작아지는 특징 맵
  디코더: Transposed Conv으로 복원
  → 픽셀마다 클래스 예측

U-Net (2015, 의료영상):
  Skip Connection으로 인코더 정보를 디코더에 직접 전달
  → 세밀한 경계 복원

DeepLab v3+:
  Atrous(팽창) Convolution으로 수용 영역 확대
  ASPP (Atrous Spatial Pyramid Pooling)
```

---

## Part 3. ViT (Vision Transformer)

### 3.1 왜 Transformer를 Vision에 쓰는가

CNN의 한계:
```
1. 귀납적 편향 (Inductive Bias)
   → 항상 지역적(local) 패턴만 봄
   → 멀리 떨어진 픽셀 간 관계 파악이 느림

2. 고정된 수용 영역(Receptive Field)
   → 깊어야만 전역적(global) 정보 획득

3. 규모 확장의 한계
   → 데이터가 많아질수록 Transformer에 뒤처짐
```

Transformer의 장점:
```
1. Self-Attention으로 모든 패치 간 관계를 한 번에 계산
2. 데이터 스케일에 비례한 성능 향상 (Scaling Law)
3. 사전학습 → 파인튜닝 패러다임 (BERT, GPT와 동일)
4. 자연어와 같은 구조 → 멀티모달(VLM) 통합 용이
```

---

### 3.2 Patch Embedding

**핵심 아이디어: "이미지를 단어처럼 취급"**

```
입력 이미지: (H, W, C) = (224, 224, 3)
패치 크기: P = 16

패치 수: N = (H/P) × (W/P) = 14 × 14 = 196개

각 패치 크기: (P, P, C) = (16, 16, 3) = 768 차원
                              ↓
                   Linear Projection (768 → D)
                              ↓
                   패치 토큰 시퀀스: (196, D)

수식:
x_patch_i ∈ R^(P²·C)   (i번째 패치를 펼친 벡터)
z_i = x_patch_i · E      (E: 임베딩 행렬, R^(P²C × D))
```

**[CLS] 토큰과 위치 인코딩 추가:**
```
z_0 = [z_cls ; z_1 · E; z_2 · E; ...; z_N · E] + E_pos

z_cls : 학습 가능한 분류 토큰
E_pos : 위치 인코딩 (R^(N+1) × D)
최종 시퀀스 길이: N+1 = 197
```

---

### 3.3 Multi-Head Self-Attention (수식)

**단일 헤드 Self-Attention:**
```
Q = XW_Q  (Query)
K = XW_K  (Key)
V = XW_V  (Value)

Attention(Q, K, V) = softmax(QK^T / √d_k) · V

d_k: 키 차원 (차원이 크면 내적값이 커지므로 √d_k로 스케일링)
```

**Multi-Head Attention:**
```
head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)

MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W^O

h: 헤드 수 (ViT-Base: h=12)
d_k = D / h  (각 헤드의 차원)
```

**복잡도 분석:**
```
Self-Attention 복잡도: O(N² · D)
  → N=196 패치, D=768 → 매 레이어마다 196²=38,416 쌍 계산
  → 이미지 해상도가 커지면 N²에 비례해 폭발

해결책: Swin Transformer (윈도우 Attention), Flash Attention
```

---

### 3.4 ViT 전체 아키텍처

```
입력 이미지 (224×224×3)
       │
       ▼
Patch Embedding (196 패치 + CLS 토큰 → 197 × 768)
       │
       ▼
Position Embedding 추가
       │
       ▼
┌─────────────────────────────┐
│   Transformer Encoder × L   │ ← L=12 (ViT-Base)
│                             │
│  ┌─────────────────────┐   │
│  │ LayerNorm           │   │
│  │ Multi-Head Attn     │   │ + Residual
│  │ LayerNorm           │   │
│  │ MLP (FFN)           │   │ + Residual
│  └─────────────────────┘   │
└─────────────────────────────┘
       │
       ▼
CLS 토큰 추출 (768차원)
       │
       ▼
MLP Head → 클래스 예측 (1000)
```

**ViT 변형 모델 크기:**

| 모델 | 레이어(L) | 헤드(h) | 차원(D) | 파라미터 |
|------|----------|--------|--------|---------|
| ViT-Tiny | 12 | 3 | 192 | 5.7M |
| ViT-Small | 12 | 6 | 384 | 22M |
| ViT-Base | 12 | 12 | 768 | 86M |
| ViT-Large | 24 | 16 | 1024 | 307M |
| ViT-Huge | 32 | 16 | 1280 | 632M |
| InternViT-6B | 48 | 32 | 3200 | 6B |

---

### 3.5 CNN vs ViT 비교

| 항목 | CNN | ViT |
|------|-----|-----|
| **귀납적 편향** | 강함 (지역성, 평행이동 불변) | 약함 (데이터로 학습) |
| **소규모 데이터** | 강함 | 약함 (사전학습 필수) |
| **대규모 데이터** | 포화됨 | 계속 향상 (Scaling) |
| **전역 의존성** | 깊어야 가능 | 1레이어부터 가능 |
| **계산 복잡도** | O(N · K²) | O(N² · D) |
| **추론 속도** | 빠름 | 상대적 느림 |
| **VLM 통합** | 어색함 | 자연스러움 (토큰 구조) |
| **대표 모델** | ResNet, EfficientNet | ViT, Swin, DeiT |

---

## Part 4. VLM 연결 (Vision → Language)

### 4.1 CLIP: 시각-언어 정렬

```
학습 방식 (Contrastive Learning):

배치 N개의 (이미지, 텍스트) 쌍:
  이미지 인코더 → I_1, I_2, ..., I_N  (N × D)
  텍스트 인코더 → T_1, T_2, ..., T_N  (N × D)

유사도 행렬 (N × N):
  S_ij = (I_i · T_j) / τ  (τ: 온도 파라미터)

손실:
  L = -(1/N) Σ_i [log softmax(S_ii along row)
                + log softmax(S_ii along col)] / 2

→ 대각선(매칭 쌍)의 유사도 최대화
→ 비대각선(비매칭)의 유사도 최소화
```

### 4.2 VLM의 Vision Encoder로서의 ViT

```
CLIP / SigLIP 학습된 ViT:
  → 이미지의 의미론적 특징을 언어 공간과 정렬된 벡터로 변환
  → 이 벡터가 VLM의 시각 입력이 됨

VLM에서의 역할:
  이미지 → ViT (Frozen) → 패치 토큰 (196 × 768)
                                    ↓
                           Projector (MLP)
                                    ↓
                           LLM 입력 공간 (196 × 4096)
                                    ↓
                           LLM (텍스트와 함께 처리)
```

### 4.3 Projector (MLP / Q-Former)

**MLP Projector (LLaVA 방식):**
```
입력: 시각 토큰 (N_v × D_vision)
처리: Linear(D_vision, D_llm) → GELU → Linear(D_llm, D_llm)
출력: (N_v × D_llm)

장점: 단순, 빠름, 성능 좋음
단점: 토큰 수 고정 (N_v개 그대로)
```

**Q-Former (BLIP-2 방식):**
```
입력: 시각 토큰 (N_v × D_vision) + 학습 가능 쿼리 (32 × D)
처리: Cross-Attention (쿼리 ↔ 시각 토큰)
출력: (32 × D_llm)  ← 항상 32개 토큰으로 압축

장점: 토큰 수 제어 가능, 계산 효율
단점: 정보 손실 가능
```

**Qwen2.5-VL 방식 (4→1 압축):**
```
4개 인접 시각 토큰 → Concat → MLP → 1개 토큰
→ 196개 토큰 → 49개 토큰 (75% 압축)
→ 고해상도 이미지도 효율적 처리
```

---

## Part 5. 코드 파일 안내

### cv_basics.py
OpenCV 기반 이미지 기초 실습
- 이미지 읽기/쓰기/표시
- 색공간 변환 (BGR/HSV/Lab)
- 주요 필터 적용 (가우시안, 소벨, 샤프닝)
- Canny 엣지 검출
- SIFT/ORB 특징점 추출

### cnn_from_scratch.py
NumPy로만 CNN 구현 (역전파 포함)
- Conv2D 순전파/역전파
- MaxPool2D
- BatchNorm
- 소규모 LeNet 스타일 학습 루프

### vit_from_scratch.py
PyTorch로 ViT 직접 구현
- PatchEmbedding
- MultiHeadSelfAttention
- TransformerEncoder Block
- 전체 ViT 클래스
- ImageNet 스타일 추론 데모

### vlm_pipeline.py
CLIP 스타일 VLM 파이프라인
- 이미지 → ViT → 시각 임베딩
- 텍스트 → Transformer → 텍스트 임베딩
- 대조 손실 계산
- Zero-shot 분류 데모
- Qwen2.5-VL 추론 연동

---

## 참고 논문

| 논문 | 연도 | 핵심 기여 |
|------|------|---------|
| LeCun et al., LeNet | 1998 | CNN 기초 |
| Krizhevsky et al., AlexNet | 2012 | 딥러닝 CV 혁명 |
| He et al., ResNet | 2015 | Residual Connection |
| Redmon et al., YOLOv1 | 2016 | 실시간 객체 감지 |
| Dosovitskiy et al., ViT | 2020 | Transformer → Vision |
| Radford et al., CLIP | 2021 | 시각-언어 대조 학습 |
| Liu et al., LLaVA | 2023 | Visual Instruction Tuning |
| Bai et al., Qwen2.5-VL | 2025 | 최신 VLM 아키텍처 |