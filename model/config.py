from dataclasses import dataclass


@dataclass
class ModelConfig:
    # --- Vocabulary ---
    vocab_size: int = 32_000

    # --- Dimensions ---
    hidden_size: int = 768
    num_layers: int = 8
    num_heads: int = 12       # query heads; head_dim = hidden_size / num_heads = 64
    num_kv_heads: int = 4     # key/value heads (GQA); must divide num_heads evenly
    intermediate_size: int = 2048  # SwiGLU inner dim; 3 matrices: gate, up, down

    # --- Sequence ---
    max_seq_len: int = 2048

    # --- RoPE ---
    rope_theta: float = 10_000.0

    # --- Normalization ---
    norm_eps: float = 1e-6

    # --- Regularization (0 during pre-training is standard) ---
    dropout: float = 0.0

    # --- Weight tying ---
    tie_embeddings: bool = True   # shares lm_head.weight with embed_tokens.weight

    # --- Special token ids (match tokenizer/tokenizer.json) ---
    pad_token_id: int = 0        # <pad>
    bos_token_id: int = 1        # <bos>
    eos_token_id: int = 2        # <eos>
    unk_token_id: int = 3        # <unk>
    im_start_token_id: int = 4   # <|im_start|>
    im_end_token_id: int = 5     # <|im_end|>

    # --- Derived (read-only helpers) ---
    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_heads == 0
        return self.hidden_size // self.num_heads

    @property
    def kv_heads_per_group(self) -> int:
        assert self.num_heads % self.num_kv_heads == 0
        return self.num_heads // self.num_kv_heads
