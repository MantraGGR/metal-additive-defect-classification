"""Train a patch classifier (defect vs clean) and test it on a build it has never seen.

Needs the output of pre-process/make_patches.py. For each of the three builds:
  test       = every patch from that build
  validation = blocks of consecutive layers from the other two builds
  training   = the rest of the other two builds
The best epoch and the decision threshold are chosen on validation, never on test.

Two simple baselines show how far shortcuts alone would get:
  brightness = logistic regression on patch mean and standard deviation
  position   = logistic regression on where the patch sits on the powder bed

Run from anywhere:  .venv/bin/python model/train.py [--epochs 4] [--folds BUILD ...]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "patches" / "PB_128"
RESULTS = Path(__file__).resolve().parent / "results"

SEED = 42
BATCH = 128
CLEAN_PER_DEFECT = 3  # clean patches drawn per defect patch, redrawn every epoch
BLOCK = 25            # layers per block; whole blocks go to validation, as neighbours look alike
VAL_EVERY = 6         # every 6th block is validation


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_data():
    patches = np.load(DATA / "patches.npy", mmap_mode="r")
    with open(DATA / "labels.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(patches), "labels.csv and patches.npy do not match"
    return (patches, np.array([int(r["label"]) for r in rows]), np.array([r["build"] for r in rows]),
            np.array([int(r["layer"]) for r in rows]), np.array([[int(r["x"]), int(r["y"])] for r in rows]))


def to_input(batch, std, device):
    """uint8 patches -> model input. Removing each patch's mean hides the uneven lighting."""
    x = torch.from_numpy(batch).to(device).float().unsqueeze(1)
    return (x - x.mean(dim=(2, 3), keepdim=True)) / std


def augment(x):
    """Random flips and contrast. Not 90-degree turns, because recoater streaks are horizontal."""
    n = len(x)
    flip = torch.rand(n, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(3), x)
    flip = torch.rand(n, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(2), x)
    return x * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=x.device))


def build_model():
    """ImageNet-pretrained ResNet18, adapted to 1 input channel and 1 output."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    first = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    first.weight.data = model.conv1.weight.data.sum(dim=1, keepdim=True)
    model.conv1 = first
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


@torch.no_grad()
def predict(model, patches, index, std, device):
    model.eval()
    scores = [torch.sigmoid(model(to_input(patches[i], std, device))).squeeze(1).cpu()
              for i in np.array_split(index, max(1, len(index) // 512))]
    return torch.cat(scores).numpy()


def best_threshold(y, score):
    """Threshold with the highest F1 score."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[f1[:-1].argmax()])


def evaluate(y, score, threshold):
    predicted = score >= threshold
    return {"pr_auc": average_precision_score(y, score), "roc_auc": roc_auc_score(y, score),
            "precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted),
            "false_alarm_rate": float(predicted[y == 0].mean()),
            "defect_share": float(y.mean())}


def train_cnn(patches, y, train, val, epochs, device, rng):
    defect, clean = train[y[train] == 1], train[y[train] == 0]
    sample = patches[np.sort(rng.choice(train, 4000, replace=False))].astype(np.float32)
    std = float((sample - sample.mean(axis=(1, 2), keepdims=True)).std())

    model = build_model().to(device)
    n_clean = min(len(clean), CLEAN_PER_DEFECT * len(defect))
    steps = (len(defect) + n_clean) // BATCH
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=3e-4, total_steps=steps * epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best = {"pr_auc": -1.0}
    for epoch in range(1, epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        order = rng.permutation(np.concatenate([defect, rng.choice(clean, n_clean, replace=False)]))
        for step in range(steps):
            i = order[step * BATCH:(step + 1) * BATCH]
            target = torch.from_numpy(y[i]).float().to(device)
            loss = loss_fn(model(augment(to_input(patches[i], std, device))).squeeze(1), target)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.detach()
        score = predict(model, patches, val, std, device)
        pr_auc = average_precision_score(y[val], score)
        print(f"  epoch {epoch}: loss {float(total) / steps:.4f}  validation PR-AUC {pr_auc:.4f}"
              f"  ({time.time() - start:.0f}s)", flush=True)
        if pr_auc > best["pr_auc"]:
            best = {"pr_auc": pr_auc, "epoch": epoch, "val_score": score,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    return model, std, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--folds", nargs="*", help="builds to hold out (default: all)")
    args = parser.parse_args()

    device = pick_device()
    patches, y, build, layer, position = load_data()
    patches = np.asarray(patches[:])  # about 2 GB in memory; much faster than reading from disk
    flat = patches.reshape(len(patches), -1)
    brightness = np.concatenate([np.stack([c.mean(1), c.std(1)], 1)
                                 for c in np.array_split(flat, 200)])
    is_val_block = (layer // BLOCK) % VAL_EVERY == VAL_EVERY - 1
    RESULTS.mkdir(exist_ok=True)
    print(f"device: {device}, {len(y)} patches, {y.mean():.1%} defect", flush=True)

    for held_out in args.folds or sorted(set(build)):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        test = np.flatnonzero(build == held_out)
        val = np.flatnonzero((build != held_out) & is_val_block)
        train = np.flatnonzero((build != held_out) & ~is_val_block)
        print(f"\nheld-out build {held_out}: train {len(train)}, validation {len(val)}, "
              f"test {len(test)} ({y[test].sum()} defect)", flush=True)

        model, std, best = train_cnn(patches, y, train, val, args.epochs, device, rng)
        threshold = best_threshold(y[val], best["val_score"])
        score = predict(model, patches, test, std, device)
        result = {"held_out": held_out, "best_epoch": best["epoch"], "threshold": threshold,
                  "validation": evaluate(y[val], best["val_score"], threshold),
                  "test": {"cnn": evaluate(y[test], score, threshold)}}

        baselines = {"brightness": (StandardScaler(), brightness),
                     "position": (OneHotEncoder(handle_unknown="ignore"), position)}
        for name, (step, features) in baselines.items():
            simple = make_pipeline(step, LogisticRegression(max_iter=1000, class_weight="balanced"))
            simple.fit(features[train], y[train])
            cut = best_threshold(y[val], simple.predict_proba(features[val])[:, 1])
            result["test"][name] = evaluate(y[test], simple.predict_proba(features[test])[:, 1], cut)

        for name, m in [("validation", result["validation"]), *result["test"].items()]:
            print(f"  {name:<11}" + "  ".join(f"{k} {v:.3f}" for k, v in m.items()), flush=True)
        (RESULTS / f"{held_out}.json").write_text(json.dumps(result, indent=2))
        np.savez_compressed(RESULTS / f"{held_out}_test_scores.npz", index=test, score=score, label=y[test])
        torch.save({"state_dict": best["state"], "std": std, "threshold": threshold,
                    "held_out": held_out}, RESULTS / f"{held_out}.pt")


if __name__ == "__main__":
    main()
