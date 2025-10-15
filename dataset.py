"""
The dataset module contains any dataset representation as subclass of
``torch.utils.data.Dataset``.

Instruction:
---
To give you full flexibility to implement your preprocessing pipeline,
the only class provided is ``PDTBDataset`` which is required to put in
``torch.utils.data.DataLoader``.

Other than this class, you're free and welcome to implement any function
or class needed.
"""

import json
import os
import re
from collections import Counter
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from utils import to_level

# Special tokens & defaults
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

# Tokenization & extraction
_word_re = re.compile(r"\b\w+\b|[^\w\s]")

def simple_tokenize(text: str) -> List[str]:
    if not text:
        return []
    return _word_re.findall(text.lower().strip())

def extract_multi_tokens(example: dict) -> Tuple[List[str], List[str], List[str]]:

    conn_text = example.get("Connective", {}).get("RawText", "").strip()
    conn_tokens = simple_tokenize(conn_text) if conn_text else []

    arg1_text = example.get("Arg1", {}).get("RawText", "").strip()
    arg2_text = example.get("Arg2", {}).get("RawText", "").strip()
    arg1_tokens = simple_tokenize(arg1_text) if arg1_text else []
    arg2_tokens = simple_tokenize(arg2_text) if arg2_text else []

    return conn_tokens, arg1_tokens, arg2_tokens

# Vocab & GloVe loader
def build_vocab(json_paths: List[str], min_freq: int = 2, max_size: Optional[int] = None) -> Dict[str,int]:
    counter = Counter()
    for p in json_paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                conn, a1, a2 = extract_multi_tokens(ex)
                counter.update(conn + a1 + a2)

    # keep only tokens with freq >= min_freq
    items = [(w,c) for w,c in counter.items() if c >= min_freq]
    # sort by frequency desc then alphabetically for determinism
    items.sort(key=lambda x: (-x[1], x[0]))

    if max_size is not None:
        # reserve two slots for PAD and UNK
        items = items[: max(0, max_size - 2)]

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for w,_ in items:
        if w not in vocab:
            vocab[w] = len(vocab)
    return vocab

def load_glove(glove_txt_path: str, vocab: Dict[str,int], embedding_dim: int) -> torch.Tensor:
    matrix = np.random.normal(0, 0.1, (len(vocab), embedding_dim)).astype("float32")
    matrix[vocab[PAD_TOKEN]] = 0.0
    loaded = 0

    with open(glove_txt_path, "r", encoding="utf-8", errors="ignore") as f:
        total = 0
        for _ in f:
            total += 1
        f.seek(0)

        pbar = tqdm(f, total=total, desc=f"Loading GloVe {embedding_dim}d")
        for line in pbar:
            parts = line.rstrip("\n").split()
            if len(parts) < embedding_dim + 1:
                continue
            word = parts[0]
            if word in vocab:
                try:
                    vec = np.asarray(parts[1:1+embedding_dim], dtype="float32")
                    matrix[vocab[word]] = vec
                    loaded += 1
                except Exception:
                    continue
        pbar.close()

    print(f"[GloVe] Loaded {loaded}/{len(vocab)} vectors from {os.path.basename(glove_txt_path)}")
    return torch.tensor(matrix)


class PDTBDataset(Dataset):
    """
    Stores pre-tokenized examples as tuples:
      (conn_tokens, arg1_tokens, arg2_tokens, label_id)

    representation:
      - "sparse": returns 3 BOW vectors (torch.float32) and label
      - "ids": returns 3 torch.LongTensor of token ids and label
    """
    def __init__(
            self,
            json_path: str,
            vocab: Dict[str,int],
            label_to_id: Dict[str,int],
            representation: str = "ids",  # "sparse" or "ids"
            sense_level: int = 2,
            max_conn_len: int = 20,
            max_arg_len: int = 100,
    ):
        assert representation in {"sparse", "ids"}
        self.vocab = vocab
        self.label_to_id = label_to_id
        self.representation = representation
        self.sense_level = sense_level
        self.max_conn_len = max_conn_len
        self.max_arg_len = max_arg_len

        self.examples = []
        with open(json_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                conn, a1, a2 = extract_multi_tokens(ex)
                # truncate tokens to limits
                conn = conn[:self.max_conn_len]
                a1 = a1[:self.max_arg_len]
                a2 = a2[:self.max_arg_len]
                raw_sense = ex.get("Sense", ["Unknown"])[0]
                sense = to_level(raw_sense, level=self.sense_level)
                if sense not in label_to_id:
                    # skip examples with labels not in mapping
                    continue
                label_id = label_to_id[sense]
                self.examples.append((conn, a1, a2, label_id))

    def __len__(self):
        return len(self.examples)

    # helpers
    def _to_bow(self, tokens: List[str]) -> torch.Tensor:
        vec = torch.zeros(len(self.vocab), dtype=torch.float32)
        for t in tokens:
            idx = self.vocab.get(t, self.vocab[UNK_TOKEN])
            vec[idx] = 1.0
        return vec

    def _to_ids(self, tokens: List[str]) -> torch.Tensor:
        if not tokens:
            return torch.tensor([self.vocab[UNK_TOKEN]], dtype=torch.long)
        return torch.tensor([self.vocab.get(t, self.vocab[UNK_TOKEN]) for t in tokens], dtype=torch.long)

    def __getitem__(self, idx: int):
        conn, a1, a2, label = self.examples[idx]
        if self.representation == "sparse":
            return (self._to_bow(conn), self._to_bow(a1), self._to_bow(a2)), torch.tensor(label, dtype=torch.long)
        else:
            return (self._to_ids(conn), self._to_ids(a1), self._to_ids(a2)), torch.tensor(label, dtype=torch.long)


# Collate functions for DataLoader
def collate_sparse(batch):
    """
    batch: list of ( (conn_vec, arg1_vec, arg2_vec), y )
    returns: ((conn_batch, arg1_batch, arg2_batch), y)
      where each batch is (B, |V|)
    """
    feats, ys = zip(*batch)
    conn_vecs, a1_vecs, a2_vecs = zip(*feats)
    return (torch.stack(conn_vecs, dim=0),
            torch.stack(a1_vecs, dim=0),
            torch.stack(a2_vecs, dim=0)), torch.stack(ys, dim=0)

def collate_ids(batch):
    feats, ys = zip(*batch)
    conn_list, a1_list, a2_list = zip(*feats)

    pad_id = 0  # PAD_TOKEN index is 0 in vocab building

    def pad_list(seqs):
        lengths = [len(s) for s in seqs]
        maxlen = max(lengths) if lengths else 1
        batch_ids = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            batch_ids[i, :len(s)] = s
        return batch_ids, torch.tensor(lengths, dtype=torch.long)

    conn_batch, conn_lens = pad_list(conn_list)
    a1_batch, a1_lens = pad_list(a1_list)
    a2_batch, a2_lens = pad_list(a2_list)

    return (conn_batch, a1_batch, a2_batch), (conn_lens, a1_lens, a2_lens), torch.stack(ys, dim=0)

# Build dataloaders
def build_dataloaders(
        data_dir: str,
        embedding_type: str,
        batch_size: int = 64,
        min_freq: int = 2,
        sense_level: int = 2,
        max_vocab: Optional[int] = None,
        glove_path: Optional[str] = None,
        glove_dim: int = 100,
        num_workers: int = 0,
):
    train_path = os.path.join(data_dir, "train.json")
    dev_path = os.path.join(data_dir, "dev.json")
    test_path = os.path.join(data_dir, "test.json")

    # Build label space from train (we keep all labels seen in train/dev/test to be safe)
    def gather_labels(path):
        labels = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                sense = ex.get("Sense", ["Unknown"])[0]
                labels.add(to_level(sense, level=sense_level))
        return labels

    train_labels = gather_labels(train_path)
    dev_labels = gather_labels(dev_path)
    test_labels = gather_labels(test_path)
    all_labels = sorted(train_labels | dev_labels | test_labels)
    label2id = {lab: i for i, lab in enumerate(all_labels)}

    vocab = build_vocab([train_path], min_freq=min_freq, max_size=max_vocab)

    if embedding_type == "sparse":
        collate_fn = collate_sparse
        repr_mode = "sparse"
    else:
        collate_fn = collate_ids
        repr_mode = "ids"

    # Create datasets
    train_ds = PDTBDataset(train_path, vocab, label2id, representation=repr_mode, sense_level=sense_level)
    dev_ds = PDTBDataset(dev_path, vocab, label2id, representation=repr_mode, sense_level=sense_level)
    test_ds = PDTBDataset(test_path, vocab, label2id, representation=repr_mode, sense_level=sense_level)

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)

    emb_matrix = None
    if embedding_type == "glove":
        assert glove_path is not None and os.path.exists(glove_path), f"GloVe file not found at {glove_path}"
        emb_matrix = load_glove(glove_path, vocab, glove_dim)

    return train_loader, dev_loader, test_loader, vocab, label2id, emb_matrix
