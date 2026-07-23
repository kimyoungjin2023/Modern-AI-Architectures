"""
multimodal_transformer.py
==========================
"ViT + Projector가 만든 시각 토큰이 실제로 LLM 안에서
텍스트 토큰과 어떻게 섞여서 처리되는가"를 직접 구현하며 이해하는 파일.

이전 파일들과의 관계:
  cv_basics.py         → 이미지 기초
  cnn_from_scratch.py   → CNN 구현
  vit_from_scratch.py   → ViT 구현 (Vision Encoder)
  vlm_pipeline.py        → ViT 출력을 텍스트와 정렬(CLIP) + Projector로 LLM 공간에 매핑
  multimodal_transformer.py (이 파일) → Projector가 만든 벡터를 LLM 시퀀스에 주입,
                                        Causal Attention으로 실제 텍스트 생성

다루는 내용:
  1. <image> placeholder 토큰을 실제 이미지 임베딩으로 치환하는 방법
  2. Causal Self-Attention (GPT 스타일) 직접 구현
  3. 1D 위치 인코딩 vs M-RoPE (Qwen2.5-VL의 3D 위치 인코딩) 비교
  4. Decoder-only 멀티모달 Transformer 조립
  5. Autoregressive 생성 (Greedy Decoding + 간단한 KV Cache)

실행:
  pip install torch
  python multimodal_transformer.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════
# 1. 이미지 토큰 주입 — <image> Placeholder 치환
# ═══════════════════════════════════════════════════════════

def inject_image_embeddings(token_ids: torch.Tensor,
                             text_embeds: torch.Tensor,
                             image_embeds: torch.Tensor,
                             image_token_id: int) -> torch.Tensor:
    """
    LLaVA / Qwen-VL이 실제로 하는 일:
      1. 토크나이저가 "<image>"를 image_token_id로 인코딩해서 시퀀스에 넣어둠
         (Qwen2.5-VL은 실제로 패치 수만큼 <image_pad> 토큰을 미리 배치)
      2. Vision Encoder + Projector가 만든 임베딩을,
         해당 위치에 있는 텍스트 임베딩과 "바꿔치기"

    예시 시퀀스 (image_token_id=999, 이미지 토큰 4개짜리 예시):
      입력 텍스트: "<bos> 이 [999][999][999][999] 사진을 설명해줘 <eos>"
      → [999] 위치 4개가 실제 이미지 임베딩 4개로 치환됨

    Args:
        token_ids:    (B, L)         — 정수 토큰 ID (이미지 위치엔 image_token_id)
        text_embeds:  (B, L, D)      — 토큰 임베딩 테이블을 통과한 결과
        image_embeds: (B, N_img, D)  — Vision Encoder+Projector의 출력
        image_token_id: 이미지 자리를 나타내는 특수 토큰 ID

    Returns:
        combined_embeds: (B, L, D) — 이미지 위치가 실제 이미지 벡터로 치환된 임베딩
    """
    B, L, D = text_embeds.shape
    combined = text_embeds.clone()

    for b in range(B):
        image_positions = (token_ids[b] == image_token_id).nonzero(as_tuple=True)[0]
        n_img_tokens = image_positions.shape[0]

        if n_img_tokens == 0:
            continue

        assert n_img_tokens == image_embeds.shape[1], (
            f"시퀀스 내 <image> 토큰 수({n_img_tokens})와 "
            f"실제 이미지 임베딩 개수({image_embeds.shape[1]})가 일치해야 합니다."
        )
        combined[b, image_positions] = image_embeds[b]

    return combined


def build_multimodal_sequence(text_before: list, image_token_id: int,
                               num_image_tokens: int, text_after: list) -> list:
    """
    "<bos> 이 <image>...<image> 사진을 설명해줘 <eos>" 같은
    토큰 ID 시퀀스를 만드는 헬퍼 함수.
    """
    return text_before + [image_token_id] * num_image_tokens + text_after


# ═══════════════════════════════════════════════════════════
# 2. 위치 인코딩 — 1D vs M-RoPE (Qwen2.5-VL)
# ═══════════════════════════════════════════════════════════

def get_1d_position_ids(seq_len: int) -> torch.Tensor:
    """
    표준 GPT 스타일 1D 위치: 그냥 0, 1, 2, ..., L-1
    텍스트만 다룰 때는 이걸로 충분하다.
    """
    return torch.arange(seq_len)


def get_mrope_position_ids(text_len_before: int, grid_thw: tuple,
                            text_len_after: int) -> torch.Tensor:
    """
    Qwen2.5-VL의 M-RoPE (Multimodal RoPE) 위치 계산을 단순화해서 재현.

    핵심 아이디어:
      텍스트 토큰    → (t, h, w) 위치가 모두 동일한 값 (그냥 순서대로 1씩 증가)
      이미지 토큰    → (t, h, w)가 실제 그리드 좌표를 반영
                       (같은 시간(t)의 패치들은 (h, w) 격자 위치대로 값이 다름)
      다시 텍스트    → 이미지에서 사용한 최댓값 이후부터 이어서 1씩 증가

    이렇게 하면 LLM이 "이 이미지 패치가 원래 이미지의 어느 위치였는지"를
    회전 위치 인코딩(RoPE) 안에서 직접 알 수 있다.

    Args:
        text_len_before: 이미지 앞에 오는 텍스트 토큰 수
        grid_thw:         (T, H, W) — 이미지(비디오)의 시간/높이/너비 패치 그리드 크기
                           이미지 한 장이면 T=1
        text_len_after:   이미지 뒤에 오는 텍스트 토큰 수

    Returns:
        position_ids: (3, total_len) — [temporal, height, width] 3개 축의 위치 ID
    """
    T, H, W = grid_thw
    n_image_tokens = T * H * W

    # ── 1. 이미지 앞 텍스트: 세 축 모두 동일하게 0, 1, 2, ...
    pre_pos = torch.arange(text_len_before)
    pre = torch.stack([pre_pos, pre_pos, pre_pos], dim=0)  # (3, text_len_before)

    # ── 2. 이미지 토큰: 실제 (t, h, w) 그리드 좌표
    start = text_len_before  # 텍스트 다음 위치부터 시작
    t_ids = torch.arange(T).view(T, 1, 1).expand(T, H, W).flatten()
    h_ids = torch.arange(H).view(1, H, 1).expand(T, H, W).flatten()
    w_ids = torch.arange(W).view(1, 1, W).expand(T, H, W).flatten()
    image_pos = torch.stack([t_ids, h_ids, w_ids], dim=0) + start  # (3, n_image_tokens)

    # ── 3. 이미지 뒤 텍스트: 이미지에서 사용된 최댓값 이후부터 이어서 증가
    max_image_pos = image_pos.max().item()
    post_start = max_image_pos + 1
    post_pos = torch.arange(text_len_after) + post_start
    post = torch.stack([post_pos, post_pos, post_pos], dim=0)  # (3, text_len_after)

    position_ids = torch.cat([pre, image_pos, post], dim=1)  # (3, total_len)
    return position_ids


def demo_position_encoding_comparison():
    print("=" * 60)
    print("SECTION 1: 1D 위치 vs M-RoPE 비교")
    print("=" * 60)

    text_before_len = 3     # 예: "<bos> 이 "
    grid_thw = (1, 2, 2)    # 이미지 1장, 2x2 패치 그리드 (총 4개 이미지 토큰)
    text_after_len = 4      # 예: " 사진 설명해줘 <eos>"

    total_len = text_before_len + (grid_thw[0]*grid_thw[1]*grid_thw[2]) + text_after_len

    pos_1d = get_1d_position_ids(total_len)
    pos_mrope = get_mrope_position_ids(text_before_len, grid_thw, text_after_len)

    print(f"전체 시퀀스 길이: {total_len} "
          f"(텍스트 {text_before_len} + 이미지 {grid_thw[0]*grid_thw[1]*grid_thw[2]} + 텍스트 {text_after_len})\n")

    print("1D 위치 인코딩 (일반 GPT 방식):")
    print(f"  {pos_1d.tolist()}")
    print("  → 이미지 토큰 4개도 그냥 순서대로 3,4,5,6이 되어 '2x2 격자'라는 정보가 사라짐\n")

    print("M-RoPE 위치 인코딩 (Qwen2.5-VL 방식):")
    print(f"  temporal: {pos_mrope[0].tolist()}")
    print(f"  height:   {pos_mrope[1].tolist()}")
    print(f"  width:    {pos_mrope[2].tolist()}")
    print("  → 이미지 구간(인덱스 3~6)의 height/width가 (0,0)(0,1)(1,0)(1,1) 격자를 그대로 반영")
    print("  → 텍스트로 돌아오면 이미지에서 쓰인 최댓값 다음부터 이어서 증가")


# ═══════════════════════════════════════════════════════════
# 3. Causal Self-Attention (GPT 스타일)
# ═══════════════════════════════════════════════════════════

class CausalSelfAttention(nn.Module):
    """
    수식:
      Attention(Q,K,V) = softmax( (QK^T / √d_k) + Mask ) · V

      Mask[i,j] = 0      if j <= i  (과거/현재 토큰은 볼 수 있음)
      Mask[i,j] = -inf   if j > i   (미래 토큰은 볼 수 없음 — Causal!)

    이미지 토큰도 시퀀스 안에 있는 하나의 "위치"로 취급되므로
    동일한 Causal Mask 규칙을 그대로 따른다.
    (Qwen2.5-VL 등 일부 모델은 이미지 토큰 구간에 한해 양방향 Attention을
     허용하는 변형을 쓰기도 하지만, 여기서는 표준 Causal 방식으로 통일)
    """
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads

        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor, kv_cache: dict = None) -> torch.Tensor:
        """
        x: (B, L, D)
        kv_cache: 생성(generation) 시 이전 스텝의 K, V를 재사용하기 위한 캐시
        """
        B, L, D = x.shape
        qkv = self.qkv_proj(x)  # (B, L, 3D)
        q, k, v = qkv.chunk(3, dim=-1)

        # (B, num_heads, L, head_dim)으로 reshape
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # ── KV Cache 사용 (생성 시 이전 K,V와 새 K,V를 이어붙임) ──
        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"], kv_cache["v"] = k, v

        L_k = k.shape[2]  # 캐시 사용 시 L보다 길어짐

        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, L, L_k)

        # ── Causal Mask ──
        # 캐시가 있을 때(생성 중)는 새 쿼리(항상 마지막 위치)가
        # 지금까지의 모든 키를 볼 수 있으므로 마스킹이 필요 없다.
        if kv_cache is None or L > 1:
            mask = torch.triu(torch.ones(L, L_k, device=x.device), diagonal=L_k - L + 1).bool()
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        out = attn_weights @ v  # (B, H, L, head_dim)

        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


# ═══════════════════════════════════════════════════════════
# 4. Decoder Block (Attention + FFN + Residual)
# ═══════════════════════════════════════════════════════════

class DecoderBlock(nn.Module):
    """Pre-LayerNorm 구조 — 현대 LLM(LLaMA, Qwen 등)의 표준 방식"""
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = CausalSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
        )

    def forward(self, x: torch.Tensor, kv_cache: dict = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


# ═══════════════════════════════════════════════════════════
# 5. 멀티모달 Decoder-only LLM 조립
# ═══════════════════════════════════════════════════════════

class SimpleMultimodalLLM(nn.Module):
    """
    실제 LLaVA / Qwen2.5-VL의 핵심 구조를 축소한 버전.

    forward 흐름:
      1. token_ids → 텍스트 임베딩 테이블 통과
      2. <image> 위치를 실제 image_embeds로 치환 (inject_image_embeddings)
      3. 위치 인코딩 추가 (여기서는 단순화를 위해 학습형 1D 위치 사용)
      4. Decoder Block × N 통과 (Causal Self-Attention)
      5. 최종 LM Head로 다음 토큰 확률 예측
    """
    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 num_heads: int = 4, num_layers: int = 4,
                 max_seq_len: int = 128, image_token_id: int = 999):
        super().__init__()
        self.image_token_id = image_token_id
        self.embed_dim = embed_dim

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed   = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))

        self.blocks = nn.ModuleList([
            DecoderBlock(embed_dim, num_heads) for _ in range(num_layers)
        ])
        self.norm_f  = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor, image_embeds: torch.Tensor = None,
                kv_caches: list = None, position_offset: int = 0) -> torch.Tensor:
        """
        token_ids:    (B, L)
        image_embeds: (B, N_img, D) 또는 None (텍스트만 있는 경우)
        kv_caches:    레이어별 캐시 dict의 리스트 (생성 시 사용)
        position_offset: 생성 중 이미 지나온 위치 수 (위치 인코딩 오프셋용)
        """
        B, L = token_ids.shape
        x = self.token_embed(token_ids)  # (B, L, D)

        if image_embeds is not None:
            x = inject_image_embeddings(token_ids, x, image_embeds, self.image_token_id)

        x = x + self.pos_embed[:, position_offset:position_offset + L]

        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x = block(x, cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)  # (B, L, vocab_size)
        return logits

    @torch.no_grad()
    def generate(self, token_ids: torch.Tensor, image_embeds: torch.Tensor,
                 max_new_tokens: int = 10, eos_token_id: int = None) -> torch.Tensor:
        """
        Autoregressive Greedy Decoding (KV Cache 사용)

        1. 프롬프트(이미지+텍스트) 전체를 한 번에 순전파 → 첫 캐시 생성
        2. 이후에는 직전에 생성한 토큰 1개씩만 넣어서 캐시를 재사용
           (이게 실제 서비스에서 응답 속도를 좌우하는 핵심 최적화)
        """
        self.eval()
        B = token_ids.shape[0]
        kv_caches = [dict() for _ in self.blocks]

        # ── 1단계: 프롬프트 전체 순전파 (Prefill) ──
        logits = self.forward(token_ids, image_embeds, kv_caches, position_offset=0)
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)  # (B, 1)

        generated = [next_token]
        cur_len = token_ids.shape[1]

        # ── 2단계: 토큰 하나씩 생성 (Decode) ──
        for _ in range(max_new_tokens - 1):
            logits = self.forward(next_token, image_embeds=None,
                                   kv_caches=kv_caches, position_offset=cur_len)
            next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            cur_len += 1

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return torch.cat(generated, dim=1)  # (B, num_generated)


# ═══════════════════════════════════════════════════════════
# 6. 데모: 이미지+텍스트 시퀀스 조립 → 순전파 → 생성
# ═══════════════════════════════════════════════════════════

def demo_multimodal_forward():
    print("\n" + "=" * 60)
    print("SECTION 2: 멀티모달 시퀀스 순전파 데모")
    print("=" * 60)

    torch.manual_seed(0)
    vocab_size    = 1000
    embed_dim     = 64
    image_token_id = 999
    n_image_tokens = 4   # Q-Former로 압축했다고 가정한 이미지 토큰 수

    model = SimpleMultimodalLLM(
        vocab_size=vocab_size, embed_dim=embed_dim,
        num_heads=4, num_layers=2, image_token_id=image_token_id
    )

    # 가짜 토큰 시퀀스: "<bos> 이 <image><image><image><image> 설명 <eos>"
    text_before = [1, 5]                 # "<bos> 이"
    text_after  = [10, 2]                # "설명 <eos>"
    seq = build_multimodal_sequence(text_before, image_token_id, n_image_tokens, text_after)
    token_ids = torch.tensor([seq])       # (1, L)

    # Projector를 이미 통과했다고 가정한 이미지 임베딩 (실제로는 vlm_pipeline.py의 출력)
    image_embeds = torch.randn(1, n_image_tokens, embed_dim)

    print(f"입력 토큰 시퀀스: {seq}")
    print(f"  → 999는 <image> placeholder, 실제로는 {n_image_tokens}개 이미지 벡터로 치환됨")

    logits = model(token_ids, image_embeds)
    print(f"\n순전파 출력 logits shape: {logits.shape}  (배치, 시퀀스길이, 어휘크기)")
    print(f"→ 각 위치에서 다음 토큰의 확률분포를 얻을 수 있음")


def demo_generation():
    print("\n" + "=" * 60)
    print("SECTION 3: Autoregressive 생성 데모 (KV Cache 사용)")
    print("=" * 60)

    torch.manual_seed(0)
    vocab_size = 1000
    embed_dim  = 64
    image_token_id = 999
    n_image_tokens = 4

    model = SimpleMultimodalLLM(
        vocab_size=vocab_size, embed_dim=embed_dim,
        num_heads=4, num_layers=2, image_token_id=image_token_id
    )

    prompt = build_multimodal_sequence([1, 5], image_token_id, n_image_tokens, [10])
    token_ids = torch.tensor([prompt])
    image_embeds = torch.randn(1, n_image_tokens, embed_dim)

    print(f"프롬프트: {prompt}")

    generated = model.generate(token_ids, image_embeds, max_new_tokens=8, eos_token_id=2)
    print(f"생성된 토큰: {generated[0].tolist()}")
    print("\n(학습이 안 된 모델이라 토큰 자체는 의미 없지만,")
    print(" KV Cache를 이용한 Prefill→Decode 생성 흐름 자체는 실제 LLM 서빙과 동일합니다.)")

    # KV Cache 유무에 따른 속도 비교
    import time

    def generate_no_cache(model, token_ids, image_embeds, n_steps):
        cur = token_ids.clone()
        for _ in range(n_steps):
            logits = model(cur, image_embeds if cur.shape[1] == token_ids.shape[1] else None)
            next_tok = logits[:, -1].argmax(-1, keepdim=True)
            cur = torch.cat([cur, next_tok], dim=1)
        return cur

    n_steps = 20
    t0 = time.perf_counter()
    generate_no_cache(model, token_ids, image_embeds, n_steps)
    t_no_cache = time.perf_counter() - t0

    t0 = time.perf_counter()
    model.generate(token_ids, image_embeds, max_new_tokens=n_steps)
    t_cache = time.perf_counter() - t0

    print(f"\n캐시 없이 매번 전체 시퀀스 재계산: {t_no_cache*1000:.2f} ms")
    print(f"KV Cache 사용 (직전 토큰만 계산):    {t_cache*1000:.2f} ms")
    print(f"→ 시퀀스가 짧아서 차이가 작지만, 실제 서비스처럼 시퀀스가 길어지면")
    print(f"  캐시 없는 방식은 O(L²), 캐시 있는 방식은 O(L)로 격차가 크게 벌어집니다.")


if __name__ == "__main__":
    demo_position_encoding_comparison()
    demo_multimodal_forward()
    demo_generation()
