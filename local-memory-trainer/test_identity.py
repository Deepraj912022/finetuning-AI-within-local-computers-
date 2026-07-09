from src.base_model import load_frozen_base
from src.injector import inject_memory_adapters
import torch

def test():
    model, tokenizer = load_frozen_base("HuggingFaceTB/SmolLM-135M", device="cpu")
    inp = tokenizer("Hello, world!", return_tensors="pt")
    with torch.no_grad():
        out_before = model(**inp).logits
    adapters = inject_memory_adapters(model, model.config.hidden_size, every_n=1)
    with torch.no_grad():
        out_after = model(**inp).logits
    assert torch.allclose(out_before, out_after, atol=1e-5), "Zero‑init failed!"
    print("✅ Identity test passed.")

if __name__ == "__main__":
    test()
