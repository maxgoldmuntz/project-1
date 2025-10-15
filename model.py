"""
The model module contains only neural models which are used to be trained.

Instructions:
---
The only implementation for this module is implementing multinomial logistic regression
using the subclass of ``torch.nn.Module``.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """
    Average pooling over valid (non-padded) tokens.

    x: (B, T, D)
    lengths: (B,)
    returns: (B, D)
    """
    device = x.device
    mask = torch.arange(x.size(1), device=device).unsqueeze(0) < lengths.unsqueeze(1)  # (B, T)
    mask = mask.unsqueeze(-1).type_as(x)  # (B, T, 1)
    x = x * mask
    sums = x.sum(dim=1)  # (B, D)
    denom = lengths.clamp(min=1).unsqueeze(1).float()
    return sums / denom


# Sparse models
class LogisticRegressionSparse(nn.Module):
    """Linear classifier on concatenated BOWs (or connective-only if present)."""
    def __init__(self, vocab_size: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(vocab_size * 3, num_classes)

    def forward(self, x_tuple):
        conn_vec, arg1_vec, arg2_vec = x_tuple  # each (B, |V|)
        # detect if connective exists (non-zero)
        has_conn = (conn_vec.sum(dim=1) > 0).unsqueeze(1)  # (B, 1)
        conn_only = torch.cat([conn_vec, torch.zeros_like(arg1_vec), torch.zeros_like(arg2_vec)], dim=1)
        args_only = torch.cat([torch.zeros_like(conn_vec), arg1_vec, arg2_vec], dim=1)
        combined = torch.where(has_conn.expand_as(conn_only), conn_only, args_only)
        logits = self.linear(combined)
        return F.log_softmax(logits, dim=-1)


class MLPSparse(nn.Module):
    """MLP that processes each BOW separately then combines with learned weights."""
    def __init__(self, vocab_size: int, hidden_sizes: List[int], num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.conn_linear = nn.Linear(vocab_size, hidden_sizes[0])
        self.arg1_linear = nn.Linear(vocab_size, hidden_sizes[0])
        self.arg2_linear = nn.Linear(vocab_size, hidden_sizes[0])

        self.explicit_weights = nn.Parameter(torch.tensor([0.8, 0.1, 0.1]))
        self.implicit_weights = nn.Parameter(torch.tensor([0.1, 0.45, 0.45]))

        layers = []
        last_dim = hidden_sizes[0]
        for h in hidden_sizes[1:]:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            last_dim = h
        layers.append(nn.Linear(last_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x_tuple):
        conn_vec, arg1_vec, arg2_vec = x_tuple
        conn_h = F.relu(self.conn_linear(conn_vec))
        arg1_h = F.relu(self.arg1_linear(arg1_vec))
        arg2_h = F.relu(self.arg2_linear(arg2_vec))

        has_conn = (conn_vec.sum(dim=1) > 0).float().unsqueeze(1)

        exp_w = F.softmax(self.explicit_weights, dim=0)
        imp_w = F.softmax(self.implicit_weights, dim=0)

        w0 = has_conn * exp_w[0] + (1 - has_conn) * imp_w[0]
        w1 = has_conn * exp_w[1] + (1 - has_conn) * imp_w[1]
        w2 = has_conn * exp_w[2] + (1 - has_conn) * imp_w[2]

        combined = w0 * conn_h + w1 * arg1_h + w2 * arg2_h
        logits = self.net(combined)
        return F.log_softmax(logits, dim=-1)


# Dense models
class LogisticRegressionDense(nn.Module):
    """Embed -> mean-pool -> linear"""
    def __init__(self, vocab_size: int, embedding_dim: int, num_classes: int,
                 pretrained_weights: Optional[torch.Tensor] = None, freeze_embedding: bool = False):
        super().__init__()
        if pretrained_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_weights, freeze=freeze_embedding, padding_idx=0)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.linear = nn.Linear(self.embedding.embedding_dim * 3, num_classes)

    def forward(self, ids_tuple, lengths_tuple):
        conn_ids, arg1_ids, arg2_ids = ids_tuple
        conn_l, a1_l, a2_l = lengths_tuple

        conn_emb = self.embedding(conn_ids)
        conn_p = masked_mean(conn_emb, conn_l)

        a1_emb = self.embedding(arg1_ids)
        a1_p = masked_mean(a1_emb, a1_l)

        a2_emb = self.embedding(arg2_ids)
        a2_p = masked_mean(a2_emb, a2_l)

        has_conn = (conn_l > 0).unsqueeze(1)
        conn_only = torch.cat([conn_p, torch.zeros_like(a1_p), torch.zeros_like(a2_p)], dim=1)
        args_only = torch.cat([torch.zeros_like(conn_p), a1_p, a2_p], dim=1)
        combined = torch.where(has_conn.expand_as(conn_only), conn_only, args_only)

        logits = self.linear(combined)
        return F.log_softmax(logits, dim=-1)


class MLPDense(nn.Module):
    """Embedding -> per-feature linear -> combine -> MLP"""
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_sizes: List[int], num_classes: int,
                 dropout: float = 0.1, pretrained_weights: Optional[torch.Tensor] = None, freeze_embedding: bool = False):
        super().__init__()
        if pretrained_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_weights, freeze=freeze_embedding, padding_idx=0)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.conn_linear = nn.Linear(self.embedding.embedding_dim, hidden_sizes[0])
        self.arg1_linear = nn.Linear(self.embedding.embedding_dim, hidden_sizes[0])
        self.arg2_linear = nn.Linear(self.embedding.embedding_dim, hidden_sizes[0])

        self.explicit_weights = nn.Parameter(torch.tensor([0.8, 0.1, 0.1]))
        self.implicit_weights = nn.Parameter(torch.tensor([0.1, 0.45, 0.45]))

        layers = []
        last_dim = hidden_sizes[0]
        for h in hidden_sizes[1:]:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            last_dim = h
        layers.append(nn.Linear(last_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, ids_tuple, lengths_tuple):
        conn_ids, arg1_ids, arg2_ids = ids_tuple
        conn_l, a1_l, a2_l = lengths_tuple

        conn_emb = self.embedding(conn_ids)
        conn_p = masked_mean(conn_emb, conn_l)

        a1_emb = self.embedding(arg1_ids)
        a1_p = masked_mean(a1_emb, a1_l)

        a2_emb = self.embedding(arg2_ids)
        a2_p = masked_mean(a2_emb, a2_l)

        conn_h = F.relu(self.conn_linear(conn_p))
        a1_h = F.relu(self.arg1_linear(a1_p))
        a2_h = F.relu(self.arg2_linear(a2_p))

        has_conn = (conn_l > 0).float().unsqueeze(1)
        exp_w = F.softmax(self.explicit_weights, dim=0)
        imp_w = F.softmax(self.implicit_weights, dim=0)
        w0 = has_conn * exp_w[0] + (1 - has_conn) * imp_w[0]
        w1 = has_conn * exp_w[1] + (1 - has_conn) * imp_w[1]
        w2 = has_conn * exp_w[2] + (1 - has_conn) * imp_w[2]

        combined = w0 * conn_h + w1 * a1_h + w2 * a2_h
        logits = self.net(combined)
        return F.log_softmax(logits, dim=-1)


class CNN(nn.Module):
    """TextCNN applied to the chosen sequence (connective-only if present else Arg1+Arg2 concatenated)."""
    def __init__(self, vocab_size: int, embedding_dim: int, num_classes: int,
                 num_filters: int = 100, kernel_sizes: Optional[List[int]] = None,
                 dropout: float = 0.2, pretrained_weights: Optional[torch.Tensor] = None, freeze_embedding: bool = False):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [3,4,5]
        if pretrained_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_weights, freeze=freeze_embedding, padding_idx=0)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.convs = nn.ModuleList([nn.Conv1d(self.embedding.embedding_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)
        self.kernel_sizes = kernel_sizes

    def forward(self, ids_tuple, lengths_tuple):
        conn_ids, a1_ids, a2_ids = ids_tuple
        conn_l, a1_l, a2_l = lengths_tuple

        # Build per-example concatenated input: either connective alone (if exists) or Arg1+Arg2
        B = conn_ids.size(0)
        total_len = conn_ids.size(1) + a1_ids.size(1) + a2_ids.size(1)
        ids = torch.zeros((B, total_len), dtype=conn_ids.dtype, device=conn_ids.device)
        for i in range(B):
            if conn_l[i] > 0:
                Lc = conn_ids.size(1)
                ids[i, :Lc] = conn_ids[i]
            else:
                L1 = a1_ids.size(1)
                ids[i, :L1] = a1_ids[i]
                ids[i, L1:L1 + a2_ids.size(1)] = a2_ids[i]

        emb = self.embedding(ids)  # (B, T, D)
        z = emb.transpose(1, 2)    # (B, D, T)
        conv_outs = [F.relu(conv(z)) for conv in self.convs]  # [(B, num_filters, T'), ...]
        pooled = [F.max_pool1d(c, kernel_size=c.size(2)).squeeze(2) for c in conv_outs]  # [(B, num_filters), ...]
        cat = torch.cat(pooled, dim=1)
        cat = self.dropout(cat)
        logits = self.fc(cat)
        return F.log_softmax(logits, dim=-1)
