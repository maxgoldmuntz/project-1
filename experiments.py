import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim

from main import build_model_from_args, train_one_epoch, evaluate
from dataset import build_dataloaders
from utils import set_seed, format_metrics


# ==============================
# CONFIGURATION
# ==============================

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def run_training(model, loaders, device, num_classes, is_sparse, epochs=8, lr=1e-3):
    """Reusable training routine for all experiments."""
    train_loader, dev_loader, test_loader = loaders
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.NLLLoss()

    best_f1, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, is_sparse)
        dv_loss, dv_acc, dv_p, dv_r, dv_f1 = evaluate(model, dev_loader, loss_fn, device, num_classes, is_sparse)
        print(f"[Epoch {ep}] train={tr_loss:.4f} | dev={dv_loss:.4f} | {format_metrics(dv_acc, dv_p, dv_r, dv_f1)}")
        if dv_f1 > best_f1:
            best_f1 = dv_f1
            best_state = model.state_dict()

    # Evaluate best model
    model.load_state_dict(best_state)
    te_loss, te_acc, te_p, te_r, te_f1 = evaluate(model, test_loader, loss_fn, device, num_classes, is_sparse)

    return {
        "dev_f1": best_f1,
        "test_loss": te_loss,
        "test_acc": te_acc,
        "test_p": te_p,
        "test_r": te_r,
        "test_f1": te_f1,
    }


# ==============================
# EXPERIMENT 1: Dense vs Sparse MLP
# ==============================
def experiment_1_dense_vs_sparse(data_dir, device):
    print("\n===== EXPERIMENT 1: Dense vs Sparse MLP =====")
    configs = [
        {"embedding": "sparse", "hidden_sizes": [256, 128]},
        {"embedding": "random", "hidden_sizes": [256, 128]},
    ]
    results = {}

    for cfg in configs:
        print(f"\nTraining {cfg['embedding']} MLP...")
        train_loader, dev_loader, test_loader, vocab, label2id, emb_matrix = build_dataloaders(
            data_dir=data_dir,
            embedding_type=cfg["embedding"],
            batch_size=64,
            min_freq=2,
            sense_level=2,
            glove_path=None,
        )
        num_classes = len(label2id)
        model = build_model_from_args(
            type("args", (), {
                "model": "mlp",
                "embedding": cfg["embedding"],
                "emb_dim": 100,
                "hidden_sizes": cfg["hidden_sizes"],
                "dropout": 0.1
            })(),
            vocab_size=len(vocab),
            num_classes=num_classes,
        )
        model.to(device)
        res = run_training(model, (train_loader, dev_loader, test_loader), device, num_classes, cfg["embedding"] == "sparse")
        results[cfg["embedding"]] = res

    return results


# ==============================
# EXPERIMENT 2: Pretrained vs Random
# ==============================
def experiment_2_glove_vs_random(data_dir, glove_path, device):
    print("\n===== EXPERIMENT 2: GloVe vs Random MLP =====")
    hidden_configs = [[50], [100], [200]]
    results = []

    for emb_type in ["random", "glove"]:
        for hsize in hidden_configs:
            print(f"\nTraining {emb_type} MLP with hidden={hsize}")
            train_loader, dev_loader, test_loader, vocab, label2id, emb_matrix = build_dataloaders(
                data_dir=data_dir,
                embedding_type=emb_type,
                batch_size=64,
                min_freq=2,
                sense_level=2,
                glove_path=glove_path if emb_type == "glove" else None,
                glove_dim=100,  # <-- GloVe 100D
            )
            num_classes = len(label2id)
            pretrained = emb_matrix if emb_type == "glove" else None
            model = build_model_from_args(
                type("args", (), {
                    "model": "mlp",
                    "embedding": emb_type,
                    "emb_dim": 100,  # <-- GloVe 100D
                    "hidden_sizes": hsize,
                    "dropout": 0.1
                })(),
                vocab_size=len(vocab),
                num_classes=num_classes,
                pretrained_weights=pretrained
            )
            model.to(device)
            res = run_training(model, (train_loader, dev_loader, test_loader), device, num_classes, False)
            res.update({"embedding": emb_type, "hidden_sizes": hsize})
            results.append(res)
    return results


# ==============================
# EXPERIMENT 3: Model Architecture Comparison
# ==============================
def experiment_3_model_architectures(data_dir, glove_path, device):
    print("\n===== EXPERIMENT 3: Model Architectures =====")
    model_types = ["logreg", "mlp", "cnn"]
    results = {}

    for m in model_types:
        print(f"\nTraining {m.upper()}...")
        train_loader, dev_loader, test_loader, vocab, label2id, emb_matrix = build_dataloaders(
            data_dir=data_dir,
            embedding_type="glove",
            batch_size=64,
            min_freq=2,
            sense_level=2,
            glove_path=glove_path,
            glove_dim=100,  # <-- GloVe 100D
        )
        num_classes = len(label2id)
        model = build_model_from_args(
            type("args", (), {
                "model": m,
                "embedding": "glove",
                "emb_dim": 100,  # <-- GloVe 100D
                "hidden_sizes": [200, 100],
                "dropout": 0.1
            })(),
            vocab_size=len(vocab),
            num_classes=num_classes,
            pretrained_weights=emb_matrix
        )
        model.to(device)
        res = run_training(model, (train_loader, dev_loader, test_loader), device, num_classes, False)
        results[m] = res
    return results


# ==============================
# MAIN EXECUTION
# ==============================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--glove-path", type=str, default="./glove_emb/glove.6B.100d.txt")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n💻 Using device: {device}")

    start_time = time.time()

    all_results = {
        "exp1": experiment_1_dense_vs_sparse(args.data_dir, device),
        "exp2": experiment_2_glove_vs_random(args.data_dir, args.glove_path, device),
        "exp3": experiment_3_model_architectures(args.data_dir, args.glove_path, device),
    }

    json_path = os.path.join(RESULTS_DIR, "experiment_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✅ All experiments complete! Results saved to {json_path}")

    md_path = os.path.join(RESULTS_DIR, "summary.md")
    with open(md_path, "w") as f:
        f.write("# Experiment Summary\n\n")
        f.write("## Experiment 1: Dense vs Sparse MLP\n")
        f.write(json.dumps(all_results["exp1"], indent=2))
        f.write("\n\n## Experiment 2: GloVe vs Random MLP\n")
        f.write(json.dumps(all_results["exp2"], indent=2))
        f.write("\n\n## Experiment 3: Model Architectures\n")
        f.write(json.dumps(all_results["exp3"], indent=2))
    print(f"📄 Summary written to {md_path}")
    print(f"⏱ Total runtime: {(time.time() - start_time)/60:.2f} min")
