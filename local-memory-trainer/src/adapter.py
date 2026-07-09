import torch
import torch.nn as nn
import math

class MemoryAdapter(nn.Module):
    """
    A single bottleneck adapter placed in parallel with a frozen transformer block.
    Initially output = 0, so the model behaves exactly like the base.
    """
    def __init__(self, hidden_size: int, bottleneck: int = 64):
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck, bias=False)
        self.act = nn.GELU()
        self.up   = nn.Linear(bottleneck, hidden_size, bias=False)
        # Zero init → adapter starts as identity (adds nothing)
        nn.init.zeros_(self.up.weight)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))

    def forward(self, x):
        return self.up(self.act(self.down(x)))
