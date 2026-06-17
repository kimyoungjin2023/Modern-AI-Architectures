"""
vlm_pipeline.py
================
CNN/ViT로 만든 Vision Encoder가 어떻게 VLM(Vision-Language Model)의
일부가 되는지 직접 구현하며 이해하는 파일.

다루는 내용:
  1. SimpleVisionEncoder   — vit_from_scratch.py의 ViT 재사용
  2. SimpleTextEncoder     — 간단한 Transformer 텍스트 인코더
  3. CLIP 스타일 대조 학습 (Contrastive Learning) 손실 직접 구현
  4. Zero-shot 이미지 분류 데모 (학습된 것처럼 가정한 임베딩으로)
  5. Projector (MLP / Q-Former) — Vision 토큰을 LLM 공간으로 매핑
  6. 실제 Qwen2.5-VL / CLIP API 호출 예제 (HuggingFace)

목적: "ViT가 만든 패치 토큰이 어떻게 텍스트와 연결되는가"를
      CLIP의 InfoNCE Loss부터 실제 VLM 추론까지 한 흐름으로 잇는 것.

실행:
  pip install torch numpy matplotlib
  (실제 모델 추론 부분은 추가로) pip install transformers pillow
  python vlm_pipeline.py
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════
# 1. Simple Vision Encoder (ViT 축소판)
# ═══════════════════════════════════════════════════════════

class PatchEmbedding(nn.Module):
    """이미지를 패치 토큰 시퀀스로 변환 (vit_from_scratch.py와 동일한 개념)"""
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=64):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                               kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W) -> (B, embed_dim, H/P, W/P) -> (B, N, embed_dim)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class SimpleVisionEncoder(nn.Module):
    """
    축소판 ViT — CLIP의 Vision Encoder 역할

    실제 CLIP/Qwen2.5-VL은 ViT-L/14 (300M+) 같은 거대 모델을 쓰지만
    핵심 구조(패치 임베딩 → Transformer → 풀링)는 동일하다.
    """
    def __init__(self, img_size=32, patch_size=4, in_channels=3,
                 embed_dim=64, num_heads=4, num_layers=3, output_dim=128):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 4, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        # CLIP 스타일: 최종 projection으로 공유 임베딩 공간에 매핑
        self.vision_projection = nn.Linear(embed_dim, output_dim, bias=False)

    def forward(self, x, return_patch_tokens=False):
        """
        반환:
          image_embedding: (B, output_dim) — CLIP 유사도 계산용 (CLS 토큰 기반)
          patch_tokens:     (B, N, embed_dim) — VLM Projector에 넘길 패치 토큰 (옵션)
        """
        B = x.shape[0]
        patches = self.patch_embed(x)                         # (B, N, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, patches], dim=1)       # (B, N+1, D)
        tokens = tokens + self.pos_embed

        encoded = self.encoder(tokens)
        encoded = self.norm(encoded)

        cls_output    = encoded[:, 0]      # CLS 토큰 — 전역 이미지 표현
        patch_tokens  = encoded[:, 1:]     # 패치 토큰들 — VLM에서 LLM에 전달될 부분

        image_embedding = self.vision_projection(cls_output)
        # L2 정규화 — CLIP은 항상 정규화된 임베딩으로 코사인 유사도 계산
        image_embedding = F.normalize(image_embedding, dim=-1)

        if return_patch_tokens:
            return image_embedding, patch_tokens
        return image_embedding


# ═══════════════════════════════════════════════════════════
# 2. Simple Text Encoder
# ═══════════════════════════════════════════════════════════

class SimpleTextEncoder(nn.Module):
    """
    CLIP의 Text Encoder 역할 — 간단한 Transformer
    실제 CLIP은 GPT-2 스타일 Causal Transformer를 사용하지만
    여기서는 구조 이해를 위해 표준 Encoder를 사용.
    """
    def __init__(self, vocab_size=1000, embed_dim=64, num_heads=4,
                 num_layers=3, max_len=32, output_dim=128):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed   = nn.Parameter(torch.zeros(1, max_len, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 4, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.text_projection = nn.Linear(embed_dim, output_dim, bias=False)

    def forward(self, token_ids, attention_mask=None):
        """
        token_ids: (B, L) — 정수 토큰 ID 시퀀스
        반환: (B, output_dim) — L2 정규화된 텍스트 임베딩
        """
        B, L = token_ids.shape
        x = self.token_embed(token_ids) + self.pos_embed[:, :L]

        # 패딩 마스크 처리 (옵션)
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)

        encoded = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        encoded = self.norm(encoded)

        # 마지막 유효 토큰을 텍스트 표현으로 사용 (CLIP의 EOS 토큰과 유사한 역할)
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).long() - 1
            pooled = encoded[torch.arange(B), lengths]
        else:
            pooled = encoded[:, -1]

        text_embedding = self.text_projection(pooled)
        text_embedding = F.normalize(text_embedding, dim=-1)
        return text_embedding


# ═══════════════════════════════════════════════════════════
# 3. CLIP 스타일 대조 학습 (Contrastive Learning)
# ═══════════════════════════════════════════════════════════

class CLIPModel(nn.Module):
    """
    Vision Encoder + Text Encoder + 대조 학습 손실

    핵심 수식 (InfoNCE Loss):
      logits = (I · T^T) / τ           — 이미지-텍스트 유사도 행렬 (N×N)
      L_image = CrossEntropy(logits,        diag)   — 행 방향
      L_text  = CrossEntropy(logits^T,      diag)   — 열 방향
      L = (L_image + L_text) / 2

    τ(온도, temperature)는 학습 가능한 파라미터로 두는 것이 일반적
    (CLIP 논문에서는 log-parameterized로 안정성 확보)
    """
    def __init__(self, vision_encoder: SimpleVisionEncoder,
                 text_encoder: SimpleTextEncoder, init_temperature: float = 0.07):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.text_encoder   = text_encoder
        # log-parameterized temperature (CLIP 원 논문 방식)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / init_temperature))

    def forward(self, images, token_ids, attention_mask=None):
        image_embeds = self.vision_encoder(images)                       # (B, D)
        text_embeds  = self.text_encoder(token_ids, attention_mask)      # (B, D)

        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_embeds @ text_embeds.t()  # (B, B)
        logits_per_text   = logits_per_image.t()

        return logits_per_image, logits_per_text, image_embeds, text_embeds

    def compute_loss(self, logits_per_image, logits_per_text):
        """
        대각선(i번째 이미지 ↔ i번째 텍스트)이 정답 매칭 쌍이라고 가정.
        같은 배치 안에서 나머지는 모두 negative pair로 취급한다.
        """
        B = logits_per_image.shape[0]
        labels = torch.arange(B, device=logits_per_image.device)

        loss_i2t = F.cross_entropy(logits_per_image, labels)
        loss_t2i = F.cross_entropy(logits_per_text, labels)
        return (loss_i2t + loss_t2i) / 2


def demo_contrastive_training():
    """
    CLIP의 대조 학습이 실제로 임베딩 공간을 어떻게 정렬시키는지
    작은 합성 데이터로 시연.
    """
    print("=" * 60)
    print("SECTION 1: CLIP 스타일 대조 학습 데모")
    print("=" * 60)

    torch.manual_seed(42)

    vision_encoder = SimpleVisionEncoder(img_size=32, patch_size=4,
                                          embed_dim=64, output_dim=64)
    text_encoder   = SimpleTextEncoder(vocab_size=100, embed_dim=64,
                                        max_len=10, output_dim=64)
    clip_model = CLIPModel(vision_encoder, text_encoder)

    optimizer = torch.optim.Adam(clip_model.parameters(), lr=1e-3)

    batch_size = 8
    n_steps = 100

    print(f"배치 크기: {batch_size}, 학습 스텝: {n_steps}\n")

    for step in range(n_steps):
        # 합성 데이터: 실제로는 (이미지, 캡션) 쌍이 들어가야 함
        images = torch.randn(batch_size, 3, 32, 32)
        token_ids = torch.randint(0, 100, (batch_size, 10))
        attention_mask = torch.ones(batch_size, 10)

        logits_per_image, logits_per_text, _, _ = clip_model(
            images, token_ids, attention_mask
        )
        loss = clip_model.compute_loss(logits_per_image, logits_per_text)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 20 == 0:
            # 대각선 정확도: 모델이 자기 쌍을 얼마나 잘 맞추는지
            preds = logits_per_image.argmax(dim=1)
            labels = torch.arange(batch_size)
            acc = (preds == labels).float().mean().item()
            print(f"Step {step+1:3d}/{n_steps} | Loss: {loss.item():.4f} | "
                  f"배치 내 정확도: {acc*100:.1f}%")

    print("\n주의: 실제 CLIP은 4억 개의 (이미지, 텍스트) 쌍으로 학습됩니다.")
    print("여기서는 구조와 손실 함수의 동작 원리만 확인하는 용도입니다.")


# ═══════════════════════════════════════════════════════════
# 4. Zero-shot 이미지 분류 데모
# ═══════════════════════════════════════════════════════════

def demo_zero_shot_classification():
    """
    CLIP의 가장 유명한 활용법: 학습 때 본 적 없는 클래스도
    텍스트 설명만으로 분류 가능 (Zero-shot Classification)

    원리:
      1. 후보 클래스들을 텍스트로 인코딩: "a photo of a {class}"
      2. 입력 이미지를 인코딩
      3. 이미지 임베딩과 가장 유사한 텍스트 임베딩의 클래스를 선택
    """
    print("\n" + "=" * 60)
    print("SECTION 2: Zero-shot 분류 원리 데모")
    print("=" * 60)

    torch.manual_seed(0)
    embed_dim = 64

    # 실제로는 학습된 CLIP에서 나온 임베딩이어야 하지만,
    # 여기서는 "이미 잘 정렬되었다고 가정한" 합성 임베딩으로 원리만 시연
    classes = ["cat", "dog", "car", "robot arm", "coffee mug"]
    n_classes = len(classes)

    # 클래스별 "정답 방향" 벡터를 만들고, 이미지 임베딩에 노이즈를 섞어 시뮬레이션
    class_directions = F.normalize(torch.randn(n_classes, embed_dim), dim=-1)

    def encode_text_simulated(class_idx):
        return class_directions[class_idx]

    def encode_image_simulated(true_class_idx, noise_level=0.3):
        direction = class_directions[true_class_idx]
        noisy = direction + noise_level * torch.randn(embed_dim)
        return F.normalize(noisy, dim=-1)

    text_embeds = torch.stack([encode_text_simulated(i) for i in range(n_classes)])

    print(f"분류 후보: {classes}\n")

    correct = 0
    n_test = 20
    for i in range(n_test):
        true_idx = i % n_classes
        image_embed = encode_image_simulated(true_idx)

        # 코사인 유사도 계산 (이미 정규화되어 있으므로 내적 = 코사인 유사도)
        similarities = image_embed @ text_embeds.t()
        probs = F.softmax(similarities * 10, dim=0)  # logit_scale=10 가정
        pred_idx = similarities.argmax().item()

        is_correct = (pred_idx == true_idx)
        correct += is_correct

        if i < 5:  # 처음 5개만 상세 출력
            print(f"[샘플 {i}] 정답: {classes[true_idx]:12s} | "
                  f"예측: {classes[pred_idx]:12s} | "
                  f"확률: {probs[pred_idx]:.3f} | "
                  f"{'O' if is_correct else 'X'}")

    print(f"\n전체 정확도: {correct}/{n_test} = {correct/n_test*100:.1f}%")
    print("(실제 CLIP은 ImageNet에서 파인튜닝 없이도 ~76% 정확도를 달성합니다)")


# ═══════════════════════════════════════════════════════════
# 5. Projector — Vision 토큰을 LLM 공간으로 매핑
# ═══════════════════════════════════════════════════════════

class MLPProjector(nn.Module):
    """
    LLaVA 방식 Projector — 가장 널리 쓰이는 방법

    Vision Encoder의 패치 토큰을 LLM의 임베딩 차원으로 변환한다.
    구조는 단순한 2-layer MLP면 충분하다는 것이 LLaVA-1.5의 핵심 발견.
    """
    def __init__(self, vision_dim: int, llm_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, patch_tokens):
        # patch_tokens: (B, N, vision_dim) -> (B, N, llm_dim)
        return self.proj(patch_tokens)


class QFormerProjector(nn.Module):
    """
    BLIP-2 방식 Projector — 학습 가능한 Query로 시각 정보를 압축

    장점: 패치 토큰 수(N)와 무관하게 항상 고정된 개수(num_queries)의
          토큰을 LLM에 전달 → 계산량 예측 가능, 고해상도 이미지에 유리
    """
    def __init__(self, vision_dim: int, llm_dim: int,
                 num_queries: int = 32, num_heads: int = 4):
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(torch.randn(1, num_queries, vision_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=vision_dim, num_heads=num_heads, batch_first=True
        )
        self.output_proj = nn.Linear(vision_dim, llm_dim)

    def forward(self, patch_tokens):
        """
        patch_tokens: (B, N, vision_dim) — Vision Encoder 출력
        반환: (B, num_queries, llm_dim) — 항상 고정 길이!
        """
        B = patch_tokens.shape[0]
        queries = self.queries.expand(B, -1, -1)  # (B, num_queries, vision_dim)

        # Cross-Attention: Query가 patch_tokens를 "조회"해서 압축된 표현 생성
        attn_out, _ = self.cross_attn(
            query=queries, key=patch_tokens, value=patch_tokens
        )
        return self.output_proj(attn_out)


def demo_projector_comparison():
    """두 Projector 방식의 출력 형태 차이를 비교"""
    print("\n" + "=" * 60)
    print("SECTION 3: Projector 비교 (MLP vs Q-Former)")
    print("=" * 60)

    torch.manual_seed(0)
    batch_size  = 2
    num_patches = 196   # ViT-B/16, 224x224 이미지 기준
    vision_dim  = 768   # ViT-Base 차원
    llm_dim     = 4096  # LLaMA-7B 차원

    patch_tokens = torch.randn(batch_size, num_patches, vision_dim)

    mlp_proj = MLPProjector(vision_dim, llm_dim)
    qformer_proj = QFormerProjector(vision_dim, llm_dim, num_queries=32)

    mlp_out = mlp_proj(patch_tokens)
    qformer_out = qformer_proj(patch_tokens)

    print(f"입력 패치 토큰:        {patch_tokens.shape}")
    print(f"MLP Projector 출력:    {mlp_out.shape}      ← 토큰 수 그대로 유지 (196개)")
    print(f"Q-Former 출력:         {qformer_out.shape}       ← 32개로 압축 (고정)")

    # 파라미터 수 비교
    mlp_params = sum(p.numel() for p in mlp_proj.parameters())
    qformer_params = sum(p.numel() for p in qformer_proj.parameters())
    print(f"\nMLP Projector 파라미터:     {mlp_params:,}")
    print(f"Q-Former Projector 파라미터: {qformer_params:,}")

    # LLM에 전달되는 시퀀스 길이가 추론 속도에 미치는 영향
    print(f"\n196 토큰 vs 32 토큰 → LLM Self-Attention 계산량 비율: "
          f"{(196**2)/(32**2):.1f}배 차이 (Q-Former가 훨씬 효율적)")


# ═══════════════════════════════════════════════════════════
# 6. 실제 VLM API 사용 예제 (HuggingFace)
# ═══════════════════════════════════════════════════════════

def real_clip_example():
    """
    실제 CLIP 모델로 Zero-shot 분류 실행 (HuggingFace transformers 필요)
    인터넷 연결 + 모델 다운로드가 필요하므로 try-except로 감싼다.
    """
    print("\n" + "=" * 60)
    print("SECTION 4: 실제 CLIP 모델 사용 예제 (참고 코드)")
    print("=" * 60)

    code_example = '''
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch

model     = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

image  = Image.open("robot.jpg")
labels = ["a robot arm", "a cat", "a coffee mug", "a car"]

inputs = processor(text=labels, images=image, return_tensors="pt", padding=True)

with torch.no_grad():
    outputs = model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1)

for label, prob in zip(labels, probs[0]):
    print(f"{label}: {prob:.4f}")
'''
    print(code_example)
    print("위 코드는 'pip install transformers pillow' 후 바로 실행 가능합니다.")


def real_qwen_vl_example():
    """Qwen2.5-VL 추론 참고 코드 (실행에는 GPU + 모델 다운로드 필요)"""
    print("\n" + "=" * 60)
    print("SECTION 5: Qwen2.5-VL 실제 추론 예제 (참고 코드)")
    print("=" * 60)

    code_example = '''
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": "scene.jpg"},
        {"type": "text", "text": "이 이미지에서 보이는 물체들을 설명해줘."},
    ],
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(text=[text], images=image_inputs, return_tensors="pt").to(model.device)

generated_ids = model.generate(**inputs, max_new_tokens=512)
output = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(output)
'''
    print(code_example)
    print("(이 가이드의 PatchEmbedding → SimpleVisionEncoder → MLPProjector 흐름이")
    print(" Qwen2.5-VL 내부에서 실제로 일어나는 일과 구조적으로 동일합니다.)")


# ═══════════════════════════════════════════════════════════
# 메인
# ═══════════════════════════════════════════════════════════

def main():
    print("VLM 파이프라인 — Vision Encoder부터 LLM 연결까지\n")

    demo_contrastive_training()
    demo_zero_shot_classification()
    demo_projector_comparison()
    real_clip_example()
    real_qwen_vl_example()

    print("\n" + "=" * 60)
    print("전체 흐름 정리")
    print("=" * 60)
    print("""
1. cv_basics.py          → 이미지/필터/특징점 등 고전 CV 기초
2. cnn_from_scratch.py    → CNN 순전파/역전파 직접 구현
3. vit_from_scratch.py    → ViT(Patch Embedding + Self-Attention) 직접 구현
4. vlm_pipeline.py (이 파일) → ViT 출력을 Text와 정렬(CLIP) +
                              LLM 공간으로 매핑(Projector)하는 과정

이 네 파일을 순서대로 보면 "이미지 한 장이 VLM 안에서
어떻게 텍스트와 만나는가"의 전체 그림이 완성됩니다.
""")


if __name__ == "__main__":
    main()
