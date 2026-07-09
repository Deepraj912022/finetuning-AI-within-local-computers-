import torch
from torch.utils.data import DataLoader, TensorDataset
from .adapter import MemoryAdapter
from typing import List

def train_memory_adapters(model, tokenizer, adapters: List[MemoryAdapter],
                          pairs: List[tuple], epochs: int = 1, lr: float = 5e-5,
                          batch_size: int = 2, max_len: int = 512, device="cuda"):
    # 1. Freeze base model, unfreeze only memory adapters
    for p in model.parameters():
        p.requires_grad = False
    for ad in adapters:
        for p in ad.parameters():
            p.requires_grad = True

    optimizer = torch.optim.AdamW([p for ad in adapters for p in ad.parameters()], lr=lr)

    # 2. Tokenize and create dataset
    input_ids, attn_masks, labels = [], [], []
    for prompt, completion in pairs:
        full = f"{prompt}\nAssistant: {completion}" if "Assistant:" not in prompt else f"{prompt}{completion}"
        enc = tokenizer(full, truncation=True, max_length=max_len, padding="max_length",
                        return_tensors="pt")
        # compute prompt length to mask labels
        prompt_enc = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_enc)
        lbl = enc["input_ids"].clone()
        lbl[:, :prompt_len] = -100
        input_ids.append(enc["input_ids"][0])
        attn_masks.append(enc["attention_mask"][0])
        labels.append(lbl[0])

    dataset = TensorDataset(torch.stack(input_ids), torch.stack(attn_masks), torch.stack(labels))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 3. Training
    model.train()
    for epoch in range(epochs):
        for batch in loader:
            inp, mask, lbl = [x.to(device) for x in batch]
            outputs = model(input_ids=inp, attention_mask=mask, labels=lbl)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    # 4. Return to eval + freeze adapters
    model.eval()
    for ad in adapters:
        for p in ad.parameters():
            p.requires_grad = False
