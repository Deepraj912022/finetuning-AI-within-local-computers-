from src.base_model import load_frozen_base
from src.injector import inject_memory_adapters
from src.data import load_chat_logs
from src.trainer import train_memory_adapters
import os

if __name__ == "__main__":
    # Create dummy local logs directory if not exists
    os.makedirs("./local_logs", exist_ok=True)
    if not os.path.exists("./local_logs/dummy_chat.json"):
        with open("./local_logs/dummy_chat.json", "w") as f:
            f.write('[{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": "Paris is the capital."}]')

    print("Loading base model...")
    model, tokenizer = load_frozen_base("HuggingFaceTB/SmolLM-135M", device="cpu")
    print("Injecting adapters...")
    adapters = inject_memory_adapters(model, model.config.hidden_size, every_n=1)

    # load chat logs
    pairs = load_chat_logs("./local_logs")
    print(f"Loaded {len(pairs)} training pairs. Training adapters...")
    train_memory_adapters(model, tokenizer, adapters, pairs, epochs=1, device="cpu")

    # generate
    print("Generation test...")
    prompt = "User: What's the capital of France?\nAssistant:"
    inp = tokenizer(prompt, return_tensors="pt")
    out = model.generate(**inp, max_new_tokens=20)
    print("Response:")
    print(tokenizer.decode(out[0]))
