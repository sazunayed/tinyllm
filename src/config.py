from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"

CONFIGS = {
    "small": dict(vocab=8000, dim=256, layers=6, heads=8, hidden=704, ctx=256),   # ~7M
    "full":  dict(vocab=8000, dim=512, layers=8, heads=8, hidden=1408, ctx=512),  # ~30M Note: I have a small gpu rtx 3050 8gb card.  
}
