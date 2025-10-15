"""
The main script for training the model and display the evaluation results.

Instructions:
---
Commonly, the main script contains following functions:
* ``train_loop``
* ``test_loop``
* Evaluation functions
* (Optional) Command line arguments or options
    * If you need explicit control over this script (e.g. learning rate, training size, etc.)
* (Optional) Any functions from ``utils.py`` that helps display results and evaluation

Eventually, this script should be run as
```
uv run main.py <ARGUMENTS> --<OPTIONS>
```

References:
---
https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
"""
import argparse
import os
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import build_dataloaders
from model import (
    LogisticRegressionSparse, MLPSparse,
    LogisticRegressionDense, MLPDense, CNN
)
from utils import set_seed, accuracy, precision_recall_f1, format_metrics

# ---------------------------
# Optional: disable tqdm if environment variable is set
# ---------------------------
DISABLE_TQDM = os.environ.get("DISABLE_TQDM", "0") == "1"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--model", type=str, choices=["logreg", "mlp", "cnn"], default="mlp")
    p.add_argument("--embedding", type=str, choices=["sparse", "random", "glove"], default="random")
    p.add_argument("--emb-dim", type=int, default=100)
    p.add_argument("--glove-path", type=str, default="./glove_emb/glove.6B.100d.txt")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden-sizes", type=int, nargs="*", default=[256, 128])
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--max-vocab", type=int, default=None)
    p.add_argument("--sense-level", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-cuda", action="store_true")
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, loss_fn, device, is_sparse):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Train", leave=False, disable=DISABLE_TQDM):
        optimizer.zero_grad()
        if is_sparse:
            x_tuple, y = batch
            x_tuple = tuple(x.to(device) for x in x_tuple)
            y = y.to(device)
            out = model(x_tuple)
        else:
            ids_tuple, lengths_tuple, y = batch
            ids_tuple = tuple(x.to(device) for x in ids_tuple)
            lengths_tuple = tuple(x.to(device) for x in lengths_tuple)
            y = y.to(device)
            out = model(ids_tuple, lengths_tuple)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, num_classes, is_sparse):
    model.eval()
    total_loss = 0.0
    preds_list, labels_list = [], []
    for batch in tqdm(loader, desc="Eval", leave=False, disable=DISABLE_TQDM):
        if is_sparse:
            x_tuple, y = batch
            x_tuple = tuple(x.to(device) for x in x_tuple)
            y = y.to(device)
            out = model(x_tuple)
        else:
            ids_tuple, lengths_tuple, y = batch
            ids_tuple = tuple(x.to(device) for x in ids_tuple)
            lengths_tuple = tuple(x.to(device) for x in lengths_tuple)
            y = y.to(device)
            out = model(ids_tuple, lengths_tuple)
        loss = loss_fn(out, y)
        total_loss += loss.item() * y.size(0)
        preds_list.append(out.argmax(dim=-1).cpu())
        labels_list.append(y.cpu())
    preds = torch.cat(preds_list)
    labels = torch.cat(labels_list)
    acc = accuracy(preds, labels)
    p, r, f1 = precision_recall_f1(preds, labels, num_classes=num_classes)
    return total_loss / len(loader.dataset), acc, p, r, f1


def build_model_from_args(args, vocab_size, num_classes, pretrained_weights=None):
    # Sparse models
    if args.embedding == "sparse":
        if args.model == "logreg":
            return LogisticRegressionSparse(vocab_size, num_classes)
        elif args.model == "mlp":
            return MLPSparse(vocab_size, args.hidden_sizes, num_classes, dropout=args.dropout)
        else:
            raise ValueError("CNN requires dense embeddings")
    # Dense models (ids -> embeddings)
    else:
        if args.model == "logreg":
            return LogisticRegressionDense(vocab_size, args.emb_dim, num_classes,
                                           pretrained_weights=pretrained_weights, freeze_embedding=False)
        elif args.model == "mlp":
            return MLPDense(vocab_size, args.emb_dim, args.hidden_sizes, num_classes,
                            dropout=args.dropout, pretrained_weights=pretrained_weights, freeze_embedding=False)
        elif args.model == "cnn":
            return CNN(vocab_size, args.emb_dim, num_classes,
                       dropout=args.dropout, pretrained_weights=pretrained_weights, freeze_embedding=False)
        else:
            raise ValueError(f"Unknown model: {args.model}")


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu")
    print(f"Using device: {device}")

    # Build dataloaders -- returns optional pretrained weights as emb_matrix
    train_loader, dev_loader, test_loader, vocab, label2id, emb_matrix = build_dataloaders(
        data_dir=args.data_dir,
        embedding_type=args.embedding,
        batch_size=args.batch_size,
        min_freq=args.min_freq,
        sense_level=args.sense_level,
        max_vocab=args.max_vocab,
        glove_path=args.glove_path,
        glove_dim=args.emb_dim
    )
    vocab_size = len(vocab)
    num_classes = len(label2id)
    print(f"Vocab size: {vocab_size}, #classes: {num_classes}, pad_idx: 0")
    is_sparse = args.embedding == "sparse"

    pretrained_weights = emb_matrix if args.embedding == "glove" else None

    # Build model
    model = build_model_from_args(args, vocab_size, num_classes, pretrained_weights=pretrained_weights)
    model.to(device)
    print(model)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.NLLLoss()

    best_dev_f1 = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, is_sparse)
        dv_loss, dv_acc, dv_p, dv_r, dv_f1 = evaluate(model, dev_loader, loss_fn, device, num_classes, is_sparse)
        print(f"[Epoch {ep}] train_loss={tr_loss:.4f} | dev_loss={dv_loss:.4f} | "
              f"P={dv_p:.4f} R={dv_r:.4f} f1={dv_f1:.4f} | acc={dv_acc:.4f}")
        if dv_f1 > best_dev_f1:
            best_dev_f1 = dv_f1
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    te_loss, te_acc, te_p, te_r, te_f1 = evaluate(model, test_loader, loss_fn, device, num_classes, is_sparse)
    print(f"\n[TEST] loss={te_loss:.4f} | P={te_p:.4f} R={te_r:.4f} f1={te_f1:.4f} | acc={te_acc:.4f}")


if __name__ == "__main__":
    main()
