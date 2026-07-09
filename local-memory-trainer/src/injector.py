import torch
from transformers import PreTrainedModel
from .adapter import MemoryAdapter

def inject_memory_adapters(model: PreTrainedModel, hidden_size: int, every_n: int = 4):
    """
    Returns a list of MemoryAdapter instances so we can later save/train them.
    """
    adapters = []
    # Generic layer access
    layers = getattr(model.model, "layers", None) or getattr(model.transformer, "h", None)
    if layers is None:
        raise AttributeError("Unsupported model architecture – cannot find transformer layers.")

    device = layers[0].self_attn.q_proj.weight.device

    for idx, layer in enumerate(layers):
        if idx % every_n != 0:
            continue

        adapter = MemoryAdapter(hidden_size).to(device)
        adapters.append(adapter)

        original_forward = layer.forward

        def patched_forward(layer=layer, adapter=adapter, orig=original_forward):
            def wrapper(*args, **kwargs):
                outputs = orig(*args, **kwargs)
                hidden = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
                hidden = hidden + adapter(hidden)
                if isinstance(outputs, tuple):
                    return (hidden,) + outputs[1:]
                outputs.last_hidden_state = hidden
                return outputs
            return wrapper

        layer.forward = patched_forward()

    return adapters
