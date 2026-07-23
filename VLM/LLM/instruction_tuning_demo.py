"""
instruction_tuning_demo.py
============================
VLM이 "대화형 어시스턴트"가 되는 마지막 퍼즐 조각 — Instruction Tuning.

Vision Encoder(ViT)가 이미지를 이해하고, Projector가 그걸 LLM 공간으로 옮기고,
multimodal_transformer.py에서 본 것처럼 LLM이 그 토큰을 처리할 수 있다고 해도,
"사용자 질문에 자연스럽게 답하는 방식"은 별도로 가르쳐야 한다.
이걸 가능하게 하는 것이 Visual Instruction Tuning 데이터셋과 Loss Masking이다.

다루는 내용:
  1. LLaVA 스타일 대화형 데이터셋 포맷 (JSON 구조)
  2. <image> 토큰을 실제 이미지 토큰 개수만큼 확장하는 전처리
  3. Loss Masking — "사용자 질문/이미지 토큰"은 학습 안 하고
                     "어시스턴트 답변"만 학습하는 이유와 구현
  4. 멀티턴(Multi-turn) 대화 처리
  5. 배치 collation (패딩 + attention mask)
  6. 학습 단계별 Freeze/Unfreeze 스케줄 요약

실행:
  pip install torch
  python instruction_tuning_demo.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════
# 1. 간단한 토크나이저 (실습용 — 실제로는 BPE/SentencePiece 사용)
# ═══════════════════════════════════════════════════════════

class ToyTokenizer:
    """
    실제 LLM은 BPE(Byte-Pair Encoding) 토크나이저를 쓰지만,
    여기서는 데이터 포맷과 마스킹 로직 자체를 이해하는 게 목적이므로
    단어 단위의 간단한 토크나이저로 대체한다.
    """
    def __init__(self):
        self.special_tokens = {
            "<bos>": 0, "<eos>": 1, "<pad>": 2,
            "<image>": 3,           # 이미지 placeholder (전처리 시 N개로 확장됨)
            "<im_start>": 4, "<im_end>": 5,   # 이미지 구간 경계 마커 (LLaVA 스타일)
        }
        self.vocab = dict(self.special_tokens)
        self.next_id = len(self.vocab)

    def _add_word(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab[word] = self.next_id
            self.next_id += 1
        return self.vocab[word]

    def encode(self, text: str) -> list:
        return [self._add_word(w) for w in text.strip().split()]

    def decode(self, ids: list) -> str:
        inv_vocab = {v: k for k, v in self.vocab.items()}
        return " ".join(inv_vocab.get(i, f"<unk:{i}>") for i in ids)

    @property
    def image_token_id(self):
        return self.special_tokens["<image>"]

    @property
    def pad_token_id(self):
        return self.special_tokens["<pad>"]

    @property
    def bos_token_id(self):
        return self.special_tokens["<bos>"]

    @property
    def eos_token_id(self):
        return self.special_tokens["<eos>"]


# ═══════════════════════════════════════════════════════════
# 2. LLaVA 스타일 대화 데이터 포맷
# ═══════════════════════════════════════════════════════════

# 실제 LLaVA/Qwen-VL 학습 데이터는 이런 JSON 구조를 가진다.
SAMPLE_CONVERSATIONS = [
    {
        "image": "warehouse_01.jpg",
        "conversations": [
            {"from": "human", "value": "<image> 이 창고 사진에서 위험 요소를 찾아줘"},
            {"from": "gpt",   "value": "지게차 근처에 안전선이 없고 상자가 통로를 막고 있습니다"},
        ],
    },
    {
        "image": "flood_scene_02.jpg",
        "conversations": [
            # 멀티턴 대화 — 실제 사용 패턴을 반영
            {"from": "human", "value": "<image> 이 사진에서 물 높이는 어느 정도야"},
            {"from": "gpt",   "value": "성인 무릎 높이 정도로 추정됩니다"},
            {"from": "human", "value": "차량은 안전해 보여"},
            {"from": "gpt",   "value": "아니요 차량 하부까지 물이 차 있어 위험합니다"},
        ],
    },
]


# ═══════════════════════════════════════════════════════════
# 3. <image> 토큰 확장 + Loss Masking이 적용된 샘플 빌더
# ═══════════════════════════════════════════════════════════

IGNORE_INDEX = -100  # PyTorch CrossEntropyLoss가 자동으로 무시하는 라벨 값


def build_training_sample(sample: dict, tokenizer: ToyTokenizer,
                           num_image_tokens: int = 4) -> dict:
    """
    LLaVA 스타일 대화 하나를 (input_ids, labels)로 변환.

    핵심 규칙:
      - "<image>" 텍스트 → <im_start> + <image>×N + <im_end> 로 확장
        (N = Vision Encoder+Projector가 실제로 만드는 토큰 개수, 예: Q-Former면 32개,
         MLP Projector면 패치 수 그대로. 여기서는 데모용으로 4개로 축소)
      - human의 발화(질문) 부분 → labels = IGNORE_INDEX (학습 안 함)
      - 이미지 토큰 부분        → labels = IGNORE_INDEX (학습 안 함)
      - gpt의 발화(답변) 부분  → labels = 실제 토큰 ID (여기만 학습!)

    왜 이렇게 하는가?
      모델이 "질문을 잘 만드는 법"을 배울 필요는 없다. 우리가 원하는 건
      "질문(+이미지)이 주어졌을 때 좋은 답변을 생성하는 능력"이므로
      손실(loss)도 답변 부분에서만 계산되어야 한다.
    """
    input_ids = [tokenizer.bos_token_id]
    labels    = [IGNORE_INDEX]  # <bos>도 학습 대상 아님

    for turn in sample["conversations"]:
        text = turn["value"]

        # "<image>" 텍스트를 실제 이미지 토큰 시퀀스로 치환
        if "<image>" in text:
            before, after = text.split("<image>", 1)
            before_ids = tokenizer.encode(before) if before.strip() else []
            after_ids  = tokenizer.encode(after)  if after.strip()  else []

            image_span = (
                [tokenizer.special_tokens["<im_start>"]]
                + [tokenizer.image_token_id] * num_image_tokens
                + [tokenizer.special_tokens["<im_end>"]]
            )
            turn_ids = before_ids + image_span + after_ids
        else:
            turn_ids = tokenizer.encode(text)

        input_ids.extend(turn_ids)

        if turn["from"] == "human":
            # 질문(+이미지) 구간 전체는 학습하지 않음
            labels.extend([IGNORE_INDEX] * len(turn_ids))
        else:  # "gpt" — 어시스턴트 답변
            # 답변 구간은 그대로 라벨로 사용 (여기서 실제 학습이 일어남)
            labels.extend(turn_ids)

    input_ids.append(tokenizer.eos_token_id)
    labels.append(tokenizer.eos_token_id)  # <eos> 예측도 학습 대상에 포함 (문장 끝 학습)

    return {"input_ids": input_ids, "labels": labels}


def visualize_masking(sample_dict: dict, tokenizer: ToyTokenizer):
    """input_ids와 labels를 나란히 보여줘서 마스킹이 어떻게 적용됐는지 시각화"""
    input_ids = sample_dict["input_ids"]
    labels    = sample_dict["labels"]
    inv_vocab = {v: k for k, v in tokenizer.vocab.items()}

    print(f"{'위치':>4} | {'토큰':>12} | {'입력 ID':>7} | {'라벨':>8} | 학습여부")
    print("-" * 55)
    for i, (tok_id, label) in enumerate(zip(input_ids, labels)):
        tok_str = inv_vocab.get(tok_id, f"<unk:{tok_id}>")
        is_trained = "✅ 학습" if label != IGNORE_INDEX else "⬜ 무시"
        label_str = str(label) if label != IGNORE_INDEX else "IGNORE"
        print(f"{i:>4} | {tok_str:>12} | {tok_id:>7} | {label_str:>8} | {is_trained}")


# ═══════════════════════════════════════════════════════════
# 4. 배치 Collation — 패딩 + Attention Mask
# ═══════════════════════════════════════════════════════════

def collate_batch(samples: list, pad_token_id: int) -> dict:
    """
    길이가 다른 샘플들을 하나의 배치 텐서로 묶는다.
    패딩된 부분은 attention_mask=0으로 표시해서 Attention 계산에서 제외한다.
    라벨의 패딩 부분도 IGNORE_INDEX로 채워서 loss에 영향 없도록 한다.
    """
    max_len = max(len(s["input_ids"]) for s in samples)

    batch_input_ids = []
    batch_labels    = []
    batch_attn_mask = []

    for s in samples:
        seq_len = len(s["input_ids"])
        pad_len = max_len - seq_len

        batch_input_ids.append(s["input_ids"] + [pad_token_id] * pad_len)
        batch_labels.append(s["labels"] + [IGNORE_INDEX] * pad_len)
        batch_attn_mask.append([1] * seq_len + [0] * pad_len)

    return {
        "input_ids": torch.tensor(batch_input_ids),
        "labels": torch.tensor(batch_labels),
        "attention_mask": torch.tensor(batch_attn_mask),
    }


# ═══════════════════════════════════════════════════════════
# 5. Loss 계산 데모 (실제 모델 없이 손실 함수 동작만 확인)
# ═══════════════════════════════════════════════════════════

def demo_loss_computation():
    """
    IGNORE_INDEX가 실제로 Cross-Entropy Loss에서 어떻게 무시되는지 확인.
    """
    print("\n" + "=" * 60)
    print("SECTION: Loss Masking이 실제로 작동하는 방식")
    print("=" * 60)

    vocab_size = 20
    seq_len = 6

    # 가짜 모델 출력 (logits)
    torch.manual_seed(0)
    logits = torch.randn(1, seq_len, vocab_size)

    # 라벨: 앞의 3개는 질문(무시), 뒤의 3개는 답변(학습)
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 5, 7, 2]])

    loss = F.cross_entropy(
        logits.view(-1, vocab_size), labels.view(-1),
        ignore_index=IGNORE_INDEX
    )

    print(f"라벨: {labels[0].tolist()}")
    print(f"→ IGNORE_INDEX(-100)로 표시된 위치 3개는 loss 계산에서 완전히 제외됨")
    print(f"→ 실제로 loss에 기여하는 토큰은 뒤의 3개(5, 7, 2)뿐")
    print(f"계산된 Loss: {loss.item():.4f}")

    # 검증: 수동으로 뒤 3개만 계산한 것과 같은지 확인
    manual_loss = F.cross_entropy(logits[0, 3:], labels[0, 3:])
    print(f"수동 계산(뒤 3개만): {manual_loss.item():.4f}  ← 위와 동일해야 정상")


# ═══════════════════════════════════════════════════════════
# 6. 전체 데모 실행
# ═══════════════════════════════════════════════════════════

def main():
    tokenizer = ToyTokenizer()

    print("=" * 60)
    print("SECTION 1: 단일 턴 대화 → 학습 샘플 변환")
    print("=" * 60)

    sample1 = build_training_sample(SAMPLE_CONVERSATIONS[0], tokenizer, num_image_tokens=4)
    print(f"\n원본 대화:")
    for turn in SAMPLE_CONVERSATIONS[0]["conversations"]:
        print(f"  [{turn['from']}] {turn['value']}")
    print()
    visualize_masking(sample1, tokenizer)

    print("\n" + "=" * 60)
    print("SECTION 2: 멀티턴 대화 → 학습 샘플 변환")
    print("=" * 60)

    sample2 = build_training_sample(SAMPLE_CONVERSATIONS[1], tokenizer, num_image_tokens=4)
    print(f"\n원본 대화 (멀티턴):")
    for turn in SAMPLE_CONVERSATIONS[1]["conversations"]:
        print(f"  [{turn['from']}] {turn['value']}")
    print()
    visualize_masking(sample2, tokenizer)
    print("\n→ 두 번째 human 발화('차량은 안전해 보여')도 마스킹되고,")
    print("  두 번째 gpt 답변만 다시 학습 대상이 되는 것을 확인할 수 있음")

    print("\n" + "=" * 60)
    print("SECTION 3: 배치 Collation (패딩)")
    print("=" * 60)

    batch = collate_batch([sample1, sample2], tokenizer.pad_token_id)
    print(f"input_ids shape:      {batch['input_ids'].shape}")
    print(f"labels shape:         {batch['labels'].shape}")
    print(f"attention_mask shape: {batch['attention_mask'].shape}")
    print(f"\nattention_mask[0] (짧은 샘플, 뒤에 패딩): {batch['attention_mask'][0].tolist()}")
    print(f"attention_mask[1] (긴 샘플, 패딩 없음):    {batch['attention_mask'][1].tolist()}")

    demo_loss_computation()

    print("\n" + "=" * 60)
    print("SECTION 4: 학습 단계별 Freeze/Unfreeze 스케줄")
    print("=" * 60)
    print("""
  Stage 1 (Pretraining — 정렬)
    Vision Encoder ❄️  Frozen
    Projector      🔥  학습
    LLM            ❄️  Frozen
    목적: 이미지 토큰이 언어 공간에서 "말이 되도록" 정렬만 시킴

  Stage 2 (Visual Instruction Tuning — 이 파일이 다루는 부분)
    Vision Encoder ❄️  Frozen (또는 낮은 lr로 일부 학습)
    Projector      🔥  학습
    LLM            🔥  학습 (또는 LoRA로 일부만)
    목적: 대화형으로 질문에 답하는 능력 학습 (Loss Masking 필수)

  Stage 3 (RLHF / DPO)
    전체 모델을 사람 선호도에 맞춰 미세 조정
    목적: 더 자연스럽고 안전한 답변 생성
""")


if __name__ == "__main__":
    main()
