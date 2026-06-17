"""
vit_from_scratch.py
====================
PyTorch로 Vision Transformer(ViT)를 처음부터 구현한다.
(논문 "An Image is Worth 16x16 Words" 구조를 그대로 따름)

다루는 내용:
  1. PatchEmbedding — 이미지를 패치 토큰으로 변환
  2. MultiHeadSelfAttention — 수식 그대로 구현
  3. TransformerEncoderBlock — Attention + MLP + Residual
  4. VisionTransformer — 전체 모델 조립
  5. Attention Map 시각화 (어떤 패치가 어떤 패치를 보는지)
  6. CNN과의 파라미터/연산량 비교

실행:
  pip install torch torchvision matplotlib
  python vit_from_scratch.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ═══════════════════════════════════════════════════════════
# 1. Patch Embedding
# ═══════════════════════════════════════════════════════════

class PatchEmbedding(nn.Module):
    """
    이미지를 패치 단위로 분할하고 선형 임베딩으로 변환

    수식:
        입력: (N, C, H, W)
        패치 수: num_patches = (H/P) × (W/P)
        각 패치: P × P × C 차원 벡터 → Linear Projection → D차원

    구현 트릭: Conv2d(kernel=P, stride=P)를 쓰면
              "패치 분할 + Linear Projection"을 한 번에 처리 가능!
              (커널이 패치 크기와 같으면 컨볼루션 = 패치별 선형변환)
    """
    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size    = img_size
        self.patch_size  = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # Conv2d로 패치 분할 + 임베딩을 동시에 수행
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, C, H, W)
        반환: (N, num_patches, embed_dim)
        """
        N, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, \
            f"입력 이미지 크기가 {self.img_size}와 다름: {H}x{W}"

        x = self.proj(x)              # (N, embed_dim, H/P, W/P)
        x = x.flatten(2)              # (N, embed_dim, num_patches)
        x = x.transpose(1, 2)         # (N, num_patches, embed_dim)
        return x


# ═══════════════════════════════════════════════════════════
# 2. Multi-Head Self-Attention
# ═══════════════════════════════════════════════════════════

class MultiHeadSelfAttention(nn.Module):
    """
    핵심 수식:
        Q = XW_Q,  K = XW_K,  V = XW_V
        Attention(Q,K,V) = softmax(QK^T / √d_k) · V
        MultiHead = Concat(head_1, ..., head_h) · W_O
    """
    def __init__(self, embed_dim: int = 768, num_heads: int = 12,
                 dropout: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim은 num_heads로 나누어져야 함"

        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads     # d_k
        self.scale     = self.head_dim ** -0.5       # 1/√d_k

        # Q, K, V를 한 번에 계산 (효율적)
        self.qkv  = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)   # W_O
        self.dropout = nn.Dropout(dropout)

        self.attn_weights = None  # 시각화를 위해 저장

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, num_tokens, embed_dim)
        반환: (N, num_tokens, embed_dim)
        """
        N, num_tokens, embed_dim = x.shape

        # QKV 계산 후 헤드별로 분리
        qkv = self.qkv(x)  # (N, num_tokens, 3*embed_dim)
        qkv = qkv.reshape(N, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, N, num_heads, num_tokens, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention Score: QK^T / √d_k
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale   # (N, heads, tokens, tokens)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        self.attn_weights = attn_weights.detach()  # 시각화용 캐싱

        # Attention 적용
        out = attn_weights @ v   # (N, heads, tokens, head_dim)
        out = out.transpose(1, 2).reshape(N, num_tokens, embed_dim)  # 헤드 합치기

        out = self.proj(out)  # W_O
        return out


# ═══════════════════════════════════════════════════════════
# 3. MLP (Feed-Forward Network)
# ═══════════════════════════════════════════════════════════

class MLP(nn.Module):
    """
    Transformer 블록의 FFN 부분
    구조: Linear(D → 4D) → GELU → Linear(4D → D)
    """
    def __init__(self, embed_dim: int = 768, mlp_ratio: float = 4.0,
                 dropout: float = 0.0):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


# ═══════════════════════════════════════════════════════════
# 4. Transformer Encoder Block
# ═══════════════════════════════════════════════════════════

class TransformerEncoderBlock(nn.Module):
    """
    ViT의 인코더 블록 (Pre-LayerNorm 구조)

    구조:
        x → LN → MHSA → (+residual)
          → LN → MLP  → (+residual)

    Pre-LN을 쓰는 이유: 학습이 더 안정적 (원 논문도 이 구조)
    """
    def __init__(self, embed_dim: int = 768, num_heads: int = 12,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp   = MLP(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))   # Residual Connection 1
        x = x + self.mlp(self.norm2(x))    # Residual Connection 2
        return x


# ═══════════════════════════════════════════════════════════
# 5. Vision Transformer 전체 모델
# ═══════════════════════════════════════════════════════════

class VisionTransformer(nn.Module):
    """
    전체 ViT 아키텍처:

    이미지 → PatchEmbedding → [CLS]토큰 추가 → 위치 임베딩 추가
          → TransformerEncoderBlock × L
          → [CLS] 토큰 추출 → LayerNorm → Linear → 클래스 예측
    """
    def __init__(self,
                 img_size: int = 224,
                 patch_size: int = 16,
                 in_channels: int = 3,
                 num_classes: int = 1000,
                 embed_dim: int = 768,
                 depth: int = 12,
                 num_heads: int = 12,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        super().__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # 학습 가능한 [CLS] 토큰과 위치 임베딩
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout   = nn.Dropout(dropout)

        # Transformer 인코더 블록 L개 쌓기
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # 초기화
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """
        x: (N, C, H, W)
        반환: (N, num_classes) 또는 (N, num_patches+1, embed_dim) — return_features=True일 때
        """
        N = x.shape[0]

        # 1. 패치 임베딩
        x = self.patch_embed(x)                          # (N, num_patches, D)

        # 2. CLS 토큰 추가
        cls_tokens = self.cls_token.expand(N, -1, -1)     # (N, 1, D)
        x = torch.cat([cls_tokens, x], dim=1)             # (N, num_patches+1, D)

        # 3. 위치 임베딩 추가
        x = x + self.pos_embed
        x = self.dropout(x)

        # 4. Transformer 블록들 통과
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        if return_features:
            return x   # VLM에서는 이 시각 토큰들을 그대로 사용!

        # 5. 분류 (CLS 토큰만 사용)
        cls_output = x[:, 0]            # (N, D)
        logits = self.head(cls_output)  # (N, num_classes)
        return logits

    def get_attention_maps(self) -> list:
        """각 레이어의 Attention Weight 반환 (시각화용)"""
        return [block.attn.attn_weights for block in self.blocks]


# ═══════════════════════════════════════════════════════════
# 6. 모델 크기별 팩토리 함수
# ═══════════════════════════════════════════════════════════

def vit_tiny(depth=12, **kwargs):
    return VisionTransformer(embed_dim=192, depth=depth, num_heads=3, **kwargs)

def vit_small(depth=12, **kwargs):
    return VisionTransformer(embed_dim=384, depth=depth, num_heads=6, **kwargs)

def vit_base(depth=12, **kwargs):
    return VisionTransformer(embed_dim=768, depth=depth, num_heads=12, **kwargs)

def vit_large(depth=24, **kwargs):
    return VisionTransformer(embed_dim=1024, depth=depth, num_heads=16, **kwargs)


# ═══════════════════════════════════════════════════════════
# 7. 데모 & 검증
# ═══════════════════════════════════════════════════════════

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def demo_forward_pass():
    print("="*60)
    print("1. ViT 순전파 데모")
    print("="*60)

    torch.manual_seed(42)

    # 작은 모델로 테스트 (실습용 — 빠른 실행)
    model = VisionTransformer(
        img_size=224, patch_size=16, in_channels=3,
        num_classes=1000, embed_dim=192, depth=4, num_heads=3
    )
    model.eval()

    # 가짜 이미지 배치 (2장, 224x224, RGB)
    x = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        logits = model(x)
        features = model(x, return_features=True)

    print(f"입력 shape:        {x.shape}")
    print(f"출력 logits shape: {logits.shape}  ← (배치, 클래스수)")
    print(f"시각 특징 shape:   {features.shape}  ← (배치, 패치수+1, 임베딩차원)")
    print(f"  → 패치 수: {model.patch_embed.num_patches}개 + CLS 토큰 1개 = {features.shape[1]}개")

    pred_classes = logits.argmax(dim=1)
    print(f"예측 클래스: {pred_classes.tolist()}")


def demo_model_sizes():
    print("\n" + "="*60)
    print("2. ViT 모델 크기별 파라미터 수 비교")
    print("="*60)

    configs = [
        ("ViT-Tiny",  vit_tiny),
        ("ViT-Small", vit_small),
        ("ViT-Base",  vit_base),
    ]

    print(f"{'모델':<12} {'파라미터 수':>15} {'레이어':>8} {'헤드':>6}")
    print("-" * 50)
    for name, factory in configs:
        model = factory(num_classes=1000)
        n_params = count_parameters(model)
        depth = len(model.blocks)
        heads = model.blocks[0].attn.num_heads
        print(f"{name:<12} {n_params:>15,} {depth:>8} {heads:>6}")


def demo_attention_visualization():
    print("\n" + "="*60)
    print("3. Self-Attention 동작 확인")
    print("="*60)

    torch.manual_seed(0)
    model = vit_tiny(img_size=64, patch_size=16, num_classes=10, depth=2)
    model.eval()

    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        _ = model(x)

    attn_maps = model.get_attention_maps()
    print(f"레이어 수: {len(attn_maps)}")
    print(f"각 레이어 Attention shape: {attn_maps[0].shape}")
    print(f"  → (배치, 헤드수, 쿼리토큰수, 키토큰수)")

    # 첫 번째 레이어, 첫 번째 헤드의 [CLS] 토큰이 어디를 보는지
    cls_attention = attn_maps[0][0, 0, 0, :]  # [CLS]가 모든 패치를 보는 attention
    print(f"\n[CLS] 토큰의 Attention 분포 (첫 5개 패치 대상):")
    print(f"  {cls_attention[:5].numpy()}")
    print(f"  합계: {cls_attention.sum().item():.4f}  (softmax이므로 1.0이어야 함)")


def demo_cnn_vs_vit_complexity():
    print("\n" + "="*60)
    print("4. CNN vs ViT 연산 복잡도 비교 (이론적)")
    print("="*60)

    img_sizes = [224, 384, 512]
    patch_size = 16

    print(f"{'이미지 크기':<12} {'패치 수(N)':<12} {'ViT Attn 연산(N²·D)':<22} {'CNN Conv 연산(N·K²)':<20}")
    print("-" * 70)

    D = 768   # 임베딩 차원
    K = 3     # CNN 커널 크기

    for img_size in img_sizes:
        n_patches = (img_size // patch_size) ** 2
        vit_ops = n_patches**2 * D
        cnn_ops = n_patches * K * K * D  # 대략적 비교용

        print(f"{img_size:<12} {n_patches:<12} {vit_ops:<22,} {cnn_ops:<20,}")

    print("\n→ 이미지가 커질수록 ViT의 연산량이 N²에 비례해 급격히 증가")
    print("  (Swin Transformer 등 윈도우 기반 Attention이 이를 해결하려는 시도)")


if __name__ == "__main__":
    demo_forward_pass()
    demo_model_sizes()
    demo_attention_visualization()
    demo_cnn_vs_vit_complexity()
