import argparse, math, os, time
import numpy as np, torch
from model import TinyLLM
from config import CONFIGS, DATA, CKPT

p = argparse.ArgumentParser()
p.add_argument("--size", default="small", choices=CONFIGS)
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--grad_ckpt", action="store_true")
args = p.parse_args()

c, dev, path = CONFIGS[args.size], "cuda", CKPT / f"{args.size}.pt"
train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")

def batch(data):
    idx = np.random.randint(0, len(data) - c["ctx"] - 1, args.batch)
    s = torch.from_numpy(np.stack([data[i:i + c["ctx"] + 1] for i in idx]).astype(np.int64)).to(dev)
    return s[:, :-1], s[:, 1:]

model = TinyLLM(c, args.grad_ckpt).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1, betas=(0.9, 0.95))
start = 0
CKPT.mkdir(exist_ok=True)
if os.path.exists(path):
    ck = torch.load(path, map_location=dev)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["step"]
print(f"{sum(x.numel() for x in model.parameters()) / 1e6:.1f}M params, from step {start}")

amp = lambda: torch.autocast(dev, dtype=torch.bfloat16)
t = time.time()
for step in range(start, args.steps):
    warm = min(1, (step + 1) / 500)
    cos = 0.5 * (1 + math.cos(math.pi * step / args.steps))
    for g in opt.param_groups:
        g["lr"] = 5e-4 * warm * max(cos, 0.1)
    for _ in range(args.accum):
        x, y = batch(train)
        with amp():
            loss = model(x, y) / args.accum
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)

    if (step + 1) % 100 == 0:
        model.eval()
        with torch.no_grad(), amp():
            v = sum(model(*batch(val)).item() for _ in range(20)) / 20
        model.train()
        print(f"step {step+1} val {v:.3f} ({(time.time()-t)/100:.2f} s/step)")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1}, path)
        t = time.time()
