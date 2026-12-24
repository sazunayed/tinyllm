import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def rope(x, theta=10000.0):
    B, H, T, D = x.shape
    freqs = 1.0 / theta ** (torch.arange(0, D, 2, device=x.device).float() / D)
    ang = torch.outer(torch.arange(T, device=x.device).float(), freqs)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h = c["dim"], c["hidden"]
        self.heads = c["heads"]
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))

class TinyLLM(nn.Module):
    def __init__(self, c, grad_ckpt=False):
        super().__init__()
        self.c, self.grad_ckpt = c, grad_ckpt
        self.emb = nn.Embedding(c["vocab"], c["dim"])
        self.blocks = nn.ModuleList(Block(c) for _ in range(c["layers"]))
        self.norm = nn.RMSNorm(c["dim"])
        self.head = nn.Linear(c["dim"], c["vocab"], bias=False)
        self.head.weight = self.emb.weight
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, x, y=None):
        x = self.emb(x)
        for b in self.blocks:
            x = checkpoint(b, x, use_reentrant=False) if self.grad_ckpt and self.training else b(x)
        logits = self.head(self.norm(x))
        if y is None:
            return logits
        return F.cross_entropy(logits.flatten(0, 1), y.flatten())
