# Tyrian 75M

A 75M parameter decoder-only language model built entirely from scratch in PyTorch — no HuggingFace model classes, no nanoGPT wrapping. Every component (tokenizer, architecture, data pipeline, training loop, SFT) was written with Claude.

The model is available on [Hugging Face](https://huggingface.co/redptam/tyrian-75m).

## Model Details

| Property | Value |
| :--- | :--- |
| Parameters | 74,920,704 (~75M) |
| Architecture | Decoder-only transformer |
| Hidden size | 768 |
| Layers | 8 |
| Query heads | 12 (GQA) |
| KV heads | 4 (Gemma/GQA) |
| FFN size | 2048 (SwiGLU) |
| Context length | 2048 tokens |
| Vocab size | 32,000 |
| Normalization | RMSNorm (pre-norm) |
| Position encoding | RoPE (θ=10000) |
| Attention | Flash Attention (SDPA) |
| FFN activation | SwiGLU |
| Biases | None |
| Embeddings | Tied (input = output) |

## Training

**Pretraining**

- ~17.8B tokens of English web text
- Data mix: FineWeb-Edu, Cosmopedia, StackExchange, Wikipedia, Reddit, WildChat, UltraChat, OASST2
- Custom BPE tokenizer (32K vocab, ChatML format)
- Cosine LR schedule: 3e-4 → 3e-5 with 2000-step warmup
- AdamW (β₁=0.9, β₂=0.95), weight decay 0.1
- Batch: 512K tokens/step
- Hardware: 2× RTX 5060 Ti 16GB, DDP

**SFT Fine-tuning**

- 100K examples from OpenHermes-2.5
- ChatML format with loss masking on user/system tokens
- LR: 2e-5 → 2e-6, 3 epochs

## Benchmarks

Evaluated with log-likelihood scoring (no few-shot):

| Task | Score | Random |
| :--- | :--- | :--- |
| HellaSwag | 27.8% | 25% |
| PIQA | 6im.0% | 50% |
| ARC-Easy | 39.3% | 25% |
| ARC-Challenge | 25.4% | 25% |
| WinoGrande | 51.7% | 50% |

Comparable to GPT-2 (117M) at 0.64× the parameter count.

## Usage

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained(
    "redptam/tyrian-75m",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
).cuda()

tokenizer = AutoTokenizer.from_pretrained("redptam/tyrian-75m", trust_remote_code=True)

# Chat (ChatML format)
prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
output = model.generate(**inputs, max_new_tokens=100, temperature=0.8, top_k=50,
                        stop_token_ids=(tokenizer.convert_tokens_to_ids("<|im_end|>"),))
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False))
```

## Special Tokens

| Token | ID |
| :--- | :--- |
| `\u00e2\u0080\u0098` | 0 |
| `\u00e2\u0080\u0x99` | 1 |
| `\u00e2\u0080\u0x9d` | 2 |
| `\u00e2\u0080\u0x9c` | 3 |
| `<|im_start|>` | 4 |
| `<|im_end|>` | 5 |

## License

MIT
