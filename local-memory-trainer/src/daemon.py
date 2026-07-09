import time, subprocess, torch
from pathlib import Path
from .base_model import load_frozen_base
from .injector import inject_memory_adapters
from .data import load_chat_logs, load_text_files
from .trainer import train_memory_adapters

def gpu_idle(threshold=5):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
        ).decode().strip()
        return float(out) < threshold
    except:
        # If nvidia-smi isn't available, assume not idle (fallback)
        return False

def save_adapters(adapters, path="memory_adapters.pt"):
    state = [ad.state_dict() for ad in adapters]
    torch.save(state, path)

def load_adapters(adapters, path="memory_adapters.pt"):
    if not Path(path).exists():
        return adapters
    state = torch.load(path, map_location="cpu")
    for ad, sd in zip(adapters, state):
        ad.load_state_dict(sd)
    return adapters

def run_daemon(config):
    model_id = config["model_id"]
    model, tokenizer = load_frozen_base(model_id, device="cuda" if torch.cuda.is_available() else "cpu")
    adapters = inject_memory_adapters(model, hidden_size=model.config.hidden_size,
                                      every_n=config.get("adapter_every", 4))
    # load previous adapter weights if they exist
    adapters = load_adapters(adapters, config.get("weights_path", "memory_adapters.pt"))

    log_dir = config["log_dir"]
    text_dir = config.get("text_dir", None)
    idle_threshold = config.get("idle_percent", 5)
    idle_minutes = config.get("idle_minutes", 10)
    last_train_time = time.time()

    while True:
        if gpu_idle(idle_threshold):
            if time.time() - last_train_time > idle_minutes * 60:
                print("GPU idle – starting memory fine‑tuning...")
                pairs = load_chat_logs(log_dir)
                if text_dir:
                    pairs += load_text_files(text_dir)
                if len(pairs) < 4:
                    print("Not enough new data, skipping.")
                else:
                    train_memory_adapters(model, tokenizer, adapters, pairs,
                                          epochs=1, device=model.device)
                    save_adapters(adapters, config.get("weights_path", "memory_adapters.pt"))
                    last_train_time = time.time()
                print("Training complete. Sleeping 60 seconds.")
        time.sleep(60)
