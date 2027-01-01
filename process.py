"""Data process: tokenization, dataset download + caching, and batch sampling."""
import os
import shutil
import urllib.request
 
import numpy as np
import torch
 
# Canonical sources. TinyStories (HF) is what this repo trains on (the GPT-2 paper used WebText); shakespeare (GitHub raw)
# is a tiny always-reachable fallback for smoke tests.
DATASETS = {
    "tinystories": {
        "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        "val": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    },
    "shakespeare": {
        "train": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "val": None,  # carved from the train file
    },
}
 
 
class Tokenizer:
    """GPT-2 BPE via tiktoken (kind="gpt2") or a dependency-free byte-level tokenizer (kind="bytes").
 
    The byte tokenizer is only used when asked for explicitly (``--tokenizer bytes``, e.g. for
    offline tests). If the GPT-2 vocabulary cannot be loaded this raises instead of silently
    switching, so a paid run never trains a 257-token model by accident.
    """
 
    def __init__(self, kind="gpt2"):
        self.kind = kind
        self.enc = None
        if kind == "gpt2":
            try:
                import tiktoken
                self.enc = tiktoken.get_encoding("gpt2")
            except Exception as e:
                raise RuntimeError(
                    f"Could not load the GPT-2 BPE vocabulary through tiktoken ({e}). Check the network, "
                    f"or pass --tokenizer bytes for an offline byte-level tokenizer.") from e
            self.vocab_size = self.enc.n_vocab  # 50257
            self.eot = self.enc.eot_token        # 50256
            return
        # byte-level: 256 byte values + a dedicated end-of-text id
        self.vocab_size = 257
        self.eot = 256
 
    def encode(self, text):
        if self.enc is not None:
            return self.enc.encode_ordinary(text)
        return list(text.encode("utf-8", errors="replace"))
 
    def encode_batch(self, texts):
        """Encode many documents (multi-threaded with tiktoken)."""
        if self.enc is not None:
            return self.enc.encode_ordinary_batch(texts, num_threads=os.cpu_count() or 4)
        return [self.encode(t) for t in texts]
 
    def decode(self, ids):
        ids = [int(i) for i in ids]
        if self.enc is not None:
            return self.enc.decode([i for i in ids if i != self.eot])
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")
 
 
EOT_STR = "<|endoftext|>"
 
 
def _download(url, dest):
    """Stream a (possibly multi-GB) file to disk; skip if already cached."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "gpt2-tinystories/1.0"})
    tmp = dest + ".part"
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        expected = int(r.headers.get("Content-Length") or 0)
        shutil.copyfileobj(r, f, length=1 << 24)
    got = os.path.getsize(tmp)
    if expected and got != expected:
        os.remove(tmp)
        raise IOError(f"incomplete download of {url}: got {got} bytes, expected {expected}; re-run to retry")
    os.replace(tmp, dest)
    return dest
 
 
def _iter_doc_batches(path, chunk_chars=1 << 26):
    """Yield lists of documents, split on ``<|endoftext|>``, reading the file in chunks."""
    buf = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(chunk_chars)
            if not chunk:
                break
            buf += chunk
            docs = buf.split(EOT_STR)
            buf = docs.pop()  # trailing, possibly incomplete document
            if docs:
                yield docs
    if buf.strip():
        yield [buf]
 
 
def write_docs_txt(docs, txt_path, append=False):
    """Write documents to a text file that ``prepare_dataset`` can read: one ``<|endoftext|>`` after each.
 
    A document that itself contains the literal ``<|endoftext|>`` would be split in two on reading
    (and code that mentions the token is usually tokenizer code, not typical Python), so it is skipped.
    Returns (written, skipped).
    """
    written = skipped = 0
    with open(txt_path, "a" if append else "w", encoding="utf-8") as f:
        for doc in docs:
            if EOT_STR in doc:
                skipped += 1
                continue
            f.write(doc)
            f.write(EOT_STR)
            written += 1
    return written, skipped
 
 
def tokenize_file_to_bin(txt_path, tokenizer, bin_path):
    """Tokenize a text file (documents delimited by ``<|endoftext|>``) into a flat .bin.
 
    The delimiter becomes the real end-of-text token (id 50256) instead of being
    split into ordinary sub-word pieces, and memory stays bounded for 2+ GB files.
    """
    dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
    n_tokens = 0
    with open(bin_path + ".part", "wb") as out:
        for docs in _iter_doc_batches(txt_path):
            ids = []
            for doc_ids in tokenizer.encode_batch(docs):
                ids.extend(doc_ids)
                ids.append(tokenizer.eot)
            np.asarray(ids, dtype=dtype).tofile(out)
            n_tokens += len(ids)
    os.replace(bin_path + ".part", bin_path)
    print(f"Tokenized {txt_path} -> {bin_path} ({n_tokens / 1e6:.1f}M tokens)")
    return bin_path
 
 
def _split_bin(bin_path, train_bin, val_bin, val_fraction, dtype):
    arr = np.fromfile(bin_path, dtype=dtype)
    split = int(len(arr) * (1 - val_fraction))
    arr[:split].tofile(train_bin)
    arr[split:].tofile(val_bin)
    os.remove(bin_path)
 
 
def prepare_dataset(dataset, data_root, tokenizer, val_fraction=0.1):
    """Return (train_path, val_path, dtype). Downloads + tokenizes once, then caches .bin."""
    os.makedirs(data_root, exist_ok=True)
    tag = f"{dataset}-{tokenizer.kind}" if not os.path.isfile(dataset) else \
        f"{os.path.splitext(os.path.basename(dataset))[0]}-{tokenizer.kind}"
    train_bin = os.path.join(data_root, f"{tag}-train.bin")
    val_bin = os.path.join(data_root, f"{tag}-val.bin")
    dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
 
    if os.path.exists(train_bin) and os.path.exists(val_bin):
        return train_bin, val_bin, dtype
 
    if os.path.isfile(dataset):  # an explicit local .txt path
        tmp = os.path.join(data_root, f"{tag}-all.bin")
        tokenize_file_to_bin(dataset, tokenizer, tmp)
        _split_bin(tmp, train_bin, val_bin, val_fraction, dtype)
        return train_bin, val_bin, dtype
 
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Known: {list(DATASETS)} or a path to a .txt file.")
 
    spec = DATASETS[dataset]
    train_txt = _download(spec["train"], os.path.join(data_root, f"{dataset}-train.txt"))
    if spec["val"]:
        val_txt = _download(spec["val"], os.path.join(data_root, f"{dataset}-val.txt"))
        tokenize_file_to_bin(train_txt, tokenizer, train_bin)
        tokenize_file_to_bin(val_txt, tokenizer, val_bin)
    else:
        tmp = os.path.join(data_root, f"{tag}-all.bin")
        tokenize_file_to_bin(train_txt, tokenizer, tmp)
        _split_bin(tmp, train_bin, val_bin, val_fraction, dtype)
    return train_bin, val_bin, dtype
 
 
class TokenData:
    """Memmap-backed token store with seeded random batch sampling."""
 
    def __init__(self, train_path, val_path, dtype, block_size, device, seed=1337):
        self.bins = {
            "train": np.memmap(train_path, dtype=dtype, mode="r"),
            "val": np.memmap(val_path, dtype=dtype, mode="r"),
        }
        self.block_size = block_size
        self.device = device
        self.gen = torch.Generator().manual_seed(seed)
        self.eval_gen = torch.Generator().manual_seed(seed + 1)  # eval never consumes the training stream
 
    @classmethod
    def from_arrays(cls, train_arr, val_arr, block_size, device, seed=1337):
        obj = cls.__new__(cls)
        obj.bins = {"train": train_arr, "val": val_arr}
        obj.block_size = block_size
        obj.device = device
        obj.gen = torch.Generator().manual_seed(seed)
        obj.eval_gen = torch.Generator().manual_seed(seed + 1)
        return obj
 
    def get_batch(self, split, batch_size, gen=None):
        data = self.bins[split]
        high = len(data) - self.block_size - 1
        ix = torch.randint(high, (batch_size,), generator=gen or self.gen)
        x = torch.stack([torch.from_numpy(data[i:i + self.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + self.block_size].astype(np.int64)) for i in ix])
        if self.device.startswith("cuda"):
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)
 
 
def make_synthetic(vocab_size, block_size, device, n_tokens=20000, seed=0):
    """In-memory random token data for offline --test (no network, no tokenizer)."""
    rng = np.random.default_rng(seed)
    train = rng.integers(0, vocab_size, size=n_tokens, dtype=np.int64)
    val = rng.integers(0, vocab_size, size=n_tokens // 4, dtype=np.int64)
    return TokenData.from_arrays(train, val, block_size, device, seed=seed)
 