"""Download TinyStories and tokenize it with the GPT-2 tokenizer into the files of llm.c, for tinystories_train.

The stories are the GPT-4 stories of version 2 from the Hugging Face dataset roneneldan/TinyStories. The validation
text (TinyStoriesV2-GPT4-valid.txt, 22,502,601 bytes) is downloaded whole, and the training text
(TinyStoriesV2-GPT4-train.txt) is cut after its first 600,000,000 bytes at the last complete story, about 146M tokens,
which is more than a demonstration run uses. The token files hold a header of 256 int32 with magic 20240520, version 1
and the token count, then uint16 tokens, with the end-of-text token 50256 before each story as in
dev/data/tinystories.py of llm.c. gpt2_tokenizer.bin holds the GPT-2 vocabulary as write_tokenizer of llm.c writes
it, a header of 256 int32 with magic 20240328, version 2, the vocabulary size and the end-of-text token, then a
length byte and the bytes of each token, about 372 KB. Run

    pip install numpy tiktoken
    python prepare.py --out data/tinystories
"""

import argparse
import pathlib
import struct
import urllib.request

import numpy as np
import tiktoken

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/{}"
SPLITS = {"val": ("TinyStoriesV2-GPT4-valid.txt", None), "train": ("TinyStoriesV2-GPT4-train.txt", 600_000_000)}


def download(out, name, nbytes):
    path = out / name if nbytes is None else out / f"{name}.first{nbytes}"
    if not path.exists():
        req = urllib.request.Request(URL.format(name))
        if nbytes is not None:
            req.add_header("Range", f"bytes=0-{nbytes - 1}")
        print(f"downloading {name}" + (f" (first {nbytes / 1e6:.0f} MB)" if nbytes else ""))
        with urllib.request.urlopen(req) as r, open(path.with_suffix(".part"), "wb") as f:
            while chunk := r.read(1 << 22):
                f.write(chunk)
        path.with_suffix(".part").rename(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def write_tokens(path, tokens):
    header = np.zeros(256, dtype=np.int32)
    header[:3] = (20240520, 1, len(tokens))
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())


def write_tokenizer(path, enc):
    n = enc.max_token_value + 1
    header = np.zeros(256, dtype=np.int32)
    header[:4] = (20240328, 2, n, enc.eot_token)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        for i in range(n):
            b = enc.decode_bytes([i])
            f.write(struct.pack("<B", len(b)))
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tinystories")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    write_tokenizer(out / "gpt2_tokenizer.bin", enc)
    for split, (name, nbytes) in SPLITS.items():
        stories = download(out, name, nbytes).split("<|endoftext|>")
        if nbytes is not None:
            stories = stories[:-1]  # the byte range cuts the last story
        stories = [s.strip() for s in stories if s.strip()]
        ids = enc.encode_ordinary_batch(stories, num_threads=8)
        tokens = np.fromiter((t for s in ids for t in (enc.eot_token, *s)), dtype=np.uint16)
        write_tokens(out / f"TinyStoriesV2_{split}.bin", tokens)
        print(f"{split}: {len(stories)} stories, {len(tokens) / 1e6:.1f}M tokens")


if __name__ == "__main__":
    main()
