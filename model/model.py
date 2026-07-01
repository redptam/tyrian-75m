"""
TyrianLM — 75M parameter decoder-only transformer.

Architecture choices (all standard in modern LLMs):
  RMSNorm       — pre-norm, no mean subtraction, more stable than LayerNorm
  RoPE          — rotary position embeddings on Q and K only
  GQA           — grouped-query attention: 12 Q heads share 4 KV heads
  SwiGLU        — gated FFN: output = down(silu(gate(x)) * up(x))
  No biases     — cleaner scaling; omitted in all modern LLMs
  Tied embeddings — lm_head reuses the token embedding matrix
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.rms_norm: fused CUDA kernel, no fp32 intermediate tensors stored
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


# ---------------------------------------------------------------------------
# Rotary Position Embeddings (RoPE)
# ---------------------------------------------------------------------------

def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (cos, sin) tensors of shape (max_seq_len, head_dim), both float32.
    Real-valued representation avoids dtype issues when the model is cast to bf16.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, inv_freq)          # (max_seq_len, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)       # (max_seq_len, head_dim)
    return angles.cos(), angles.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[x0..xd/2, xd/2..xd] → [-xd/2..xd, x0..xd/2]"""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    q: torch.Tensor,   # (B, T, n_heads,    head_dim)
    k: torch.Tensor,   # (B, T, n_kv_heads, head_dim)
    cos: torch.Tensor, # (T, head_dim) float32
    sin: torch.Tensor, # (T, head_dim) float32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate q and k in the model's native dtype (bf16 or fp32)."""
    # Cast rope tables to match q/k dtype, then broadcast over batch+heads
    cos = cos.to(q.dtype).unsqueeze(0).unsqueeze(2)   # (1, T, 1, head_dim)
    sin = sin.to(q.dtype).unsqueeze(0).unsqueeze(2)
    q_rot = q * cos + _rotate_half(q) * sin
    k_rot = k * cos + _rotate_half(k) * sin
    return q_rot, k_rot


# ---------------------------------------------------------------------------
# Grouped Query Attention
# ---------------------------------------------------------------------------

class GQAttention(nn.Module):
    """
    Grouped-query attention.
    num_heads Q heads share num_kv_heads KV heads.
    Each KV head is repeated (num_heads / num_kv_heads) times before the dot product.

    Using F.scaled_dot_product_attention which dispatches to Flash Attention
    when available (PyTorch >= 2.0 with flash_attn installed or CUDA kernel).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads    = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim     = config.head_dim
        self.groups       = config.kv_heads_per_group  # how many Q heads per KV head

        self.q_proj = nn.Linear(config.hidden_size, config.num_heads    * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_heads    * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,                    # (B, T, hidden)
        cos: torch.Tensor,                  # (T, head_dim) float32
        sin: torch.Tensor,                  # (T, head_dim) float32
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads,    self.head_dim)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim)

        q, k = apply_rope(q, k, cos, sin)

        # Expand KV heads to match Q head count for SDPA
        k = k.repeat_interleave(self.groups, dim=2)
        v = v.repeat_interleave(self.groups, dim=2)

        # SDPA expects (B, heads, T, head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=(mask is None))

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# SwiGLU Feed-Forward Network
# ---------------------------------------------------------------------------

class SwiGLUFFN(nn.Module):
    """
    SwiGLU: output = down( silu(gate(x)) ⊙ up(x) )
    Three weight matrices, no bias. Standard in Llama, Gemma, Qwen, etc.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj   = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.attn      = GQAttention(config)
        self.ffn_norm  = RMSNorm(config.hidden_size, config.norm_eps)
        self.ffn       = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ---------------------------------------------------------------------------
# TyrianLM
# ---------------------------------------------------------------------------

class TyrianLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers       = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.norm         = RMSNorm(config.hidden_size, config.norm_eps)
        self.lm_head      = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_embeddings:
            # Share weights: lm_head reads the same matrix as embed_tokens.
            # This saves 24.6M parameters and improves training coherence.
            self.lm_head.weight = self.embed_tokens.weight

        # Pre-compute RoPE (cos, sin) tables once; float32 so they're never corrupted
        # by bf16 casting.  Non-persistent so they're re-derived from config on load.
        rope_cos, rope_sin = precompute_rope_freqs(config.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual stream projections by 1/sqrt(2 * num_layers) per GPT-2 paper
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.num_layers))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,                  # (B, T)
        labels: Optional[torch.Tensor] = None,    # (B, T), -100 = ignore
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, f"seq len {T} > max {self.config.max_seq_len}"

        x = self.embed_tokens(input_ids)    # (B, T, hidden)
        cos = self.rope_cos[:T]             # (T, head_dim) float32
        sin = self.rope_sin[:T]             # (T, head_dim) float32

        for layer in self.layers:
            x = layer(x, cos, sin)

        x      = self.norm(x)
        logits = self.lm_head(x)                   # (B, T, vocab_size)

        loss = None
        if labels is not None:
            # Shift: predict token t+1 from token t
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,        # (1, T) prompt
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k: int = 50,
        stop_token_ids: tuple = (),     # stop as soon as any of these tokens is sampled
    ) -> torch.Tensor:
        """Greedy / top-k sampling."""
        self.eval()
        for _ in range(max_new_tokens):
            ids = input_ids[:, -self.config.max_seq_len:]
            logits, _ = self(ids)
            logits = logits[:, -1, :] / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            if stop_token_ids and next_id.item() in stop_token_ids:
                break
        return input_ids

    def count_unique_params(self) -> int:
        """Counts parameters without double-counting tied weights."""
        seen, n = set(), 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                n += p.numel()
        return n
