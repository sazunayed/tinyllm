import sys, torch
from tokenizers import Tokenizer
from model import TinyLLM
from config import CONFIGS, DATA, CKPT

size = sys.argv[1] if len(sys.argv) > 1 else "small"
prompt = sys.argv[2] if len(sys.argv) > 2 else "Once upon a time"
c = CONFIGS[size]
tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
model = TinyLLM(c).cuda().eval()
model.load_state_dict(torch.load(CKPT / f"{size}.pt")["model"])

ids = tok.encode(prompt).ids
with torch.no_grad():
    for _ in range(200):
        logits = model(torch.tensor([ids[-c["ctx"]:]]).cuda())[0, -1] / 0.8
        top = logits.topk(50)
        nxt = top.indices[torch.multinomial(top.values.softmax(-1), 1)].item()
        if nxt == tok.token_to_id("<end>"):
            break
        ids.append(nxt)
print(tok.decode(ids))
