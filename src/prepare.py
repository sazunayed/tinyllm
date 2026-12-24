import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from config import DATA

def main():
    DATA.mkdir(exist_ok=True)
    ds = load_dataset("roneneldan/TinyStories")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=8000, special_tokens=["<unk>", "<end>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(ds["train"][:200_000]["text"], trainer)
    tok.save(str(DATA / "tokenizer.json"))
    end = tok.token_to_id("<end>")

    for split, name in [("train", "train.bin"), ("validation", "val.bin")]:
        with open(DATA / name, "wb") as f:
            for i in range(0, len(ds[split]), 10_000):
                for e in tok.encode_batch(ds[split][i:i + 10_000]["text"]):
                    np.array(e.ids + [end], dtype=np.uint16).tofile(f)
                print(split, i)

if __name__ == "__main__":
    main()
