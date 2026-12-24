# TinyLLM

A small LLaMA-style language model trained on TinyStories.

## Setup
Install the CUDA build of PyTorch from pytorch.org, then:

    pip install -r requirements.txt

## Run (from this folder)
    python src/prepare.py
    python src/train.py --size small      # ~7M
    python src/train.py --size full       # ~30M
    python src/sample.py full "Once upon a time"

Out of memory: add `--batch 16 --accum 8`, then `--grad_ckpt`.
