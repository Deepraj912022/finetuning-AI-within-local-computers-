import json, glob
from pathlib import Path

def load_chat_logs(log_dir: str, user_name: str = "User", assistant_name: str = "Assistant"):
    """
    Expects .json files containing list of {role, content} messages.
    Returns list of (prompt, completion) where prompt is recent history,
    completion is the assistant's next reply.
    """
    pairs = []
    for file in Path(log_dir).glob("*.json"):
        with open(file) as f:
            messages = json.load(f)
        for i in range(len(messages)-1, 0, -1):
            if messages[i]["role"] == "assistant":
                history = []
                # grab up to 4 preceding exchanges
                j = max(0, i-8)
                while j < i:
                    if messages[j]["role"] == "user" and j+1 < len(messages) and messages[j+1]["role"] == "assistant":
                        history.append(f"{user_name}: {messages[j]['content']}\n{assistant_name}: {messages[j+1]['content']}")
                    j += 2
                prompt = "\n".join(history) if history else ""
                completion = messages[i]["content"]
                if prompt.strip():
                    pairs.append((prompt, completion))
    return pairs

def load_text_files(text_dir: str, chunk_size: int = 512):
    """
    For plain .txt files (notes, articles, etc.), create (prefix, continuation) chunks.
    """
    pairs = []
    for file in Path(text_dir).glob("*.txt"):
        with open(file) as f:
            text = f.read()
        tokens = text.split()  # simplistic, better to use tokenizer chunking later
        for i in range(0, len(tokens)-chunk_size, chunk_size//2):
            prefix = " ".join(tokens[i:i+chunk_size//2])
            target = " ".join(tokens[i+chunk_size//2:i+chunk_size])
            pairs.append((prefix, target))
    return pairs
