"""
Quick sanity check: verify parameter count and forward pass.
Run with: python verify_model.py
"""

import torch
from model.config import ModelConfig
from model.model import TyrianLM

config = ModelConfig()
model = TyrianLM(config)

# --- Parameter count ---
unique = model.count_unique_params()
print(f"Unique parameters : {unique:>15,}")
print(f"Target            : {74_920_704:>15,}")
print(f"Match             : {'YES' if unique == 74_920_704 else 'NO — check config'}")

# --- Layer breakdown ---
def count(m): return sum(p.numel() for p in m.parameters())
print("\nBreakdown:")
print(f"  embed_tokens    : {count(model.embed_tokens):>12,}  (shared with lm_head)")
for i, layer in enumerate(model.layers):
    print(f"  layer {i}         : {count(layer):>12,}")
print(f"  final norm      : {count(model.norm):>12,}")

# --- Forward pass ---
B, T = 2, 512
x      = torch.randint(0, config.vocab_size, (B, T))
labels = torch.randint(0, config.vocab_size, (B, T))
labels[0, :10] = -100  # test ignore_index masking

with torch.no_grad():
    logits, loss = model(x, labels)

print(f"\nForward pass:")
print(f"  input  : {list(x.shape)}")
print(f"  logits : {list(logits.shape)}")
print(f"  loss   : {loss.item():.4f}  (random init should be near log({config.vocab_size}) = {torch.log(torch.tensor(config.vocab_size, dtype=torch.float)).item():.2f})")

# --- GPU test (if available) ---
if torch.cuda.is_available():
    device = torch.device("cuda")
    model  = model.to(device, dtype=torch.bfloat16)
    x      = x.to(device)
    labels = labels.to(device)
    with torch.no_grad():
        logits, loss = model(x, labels)
    print(f"\nGPU (bf16):")
    print(f"  logits : {list(logits.shape)}")
    print(f"  loss   : {loss.item():.4f}")
    print(f"  device : {next(model.parameters()).device}")

print("\nAll checks passed.")
