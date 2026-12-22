"""Experimental bicycle ReID: cached real OLX + new multi-view Objectron.

Run from the Moderator-CNN checkout. Never changes production weights or manifest.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from app.items.config import VIRSConfig, _resolve_feature_space
from app.items.pipeline import create_virs_pipeline
from app.items.schemas import ItemCategory, ProcessingStatus


SEED = 42


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def canonical_id(value):
    value = str(value)
    return f"REAL_{int(value):04d}" if value.isdigit() else value


def split_objectron(ids):
    ids = sorted(set(ids))
    random.Random(SEED).shuffle(ids)
    if len(ids) < 15:
        raise ValueError("Need at least 15 Objectron video groups")
    n_test = max(3, round(len(ids) * 0.20))
    n_val = max(3, round(len(ids) * 0.16))
    return {
        "train": set(ids[n_test + n_val:]),
        "validation": set(ids[n_test:n_test + n_val]),
        "test": set(ids[:n_test]),
    }


def extract_objectron(root, run, known_hashes, split_from=None):
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    groups = {p.name: sorted(p.glob("*.jpg")) for p in folders}
    # Assign all frames of each video to one split before inference.
    available = {key for key, paths in groups.items() if paths}

    if split_from is None:
        split = split_objectron(available)
    else:
        previous = load(split_from)["split"]
        split = {key: set(ids) for key, ids in previous.items()}

        assigned = set().union(*split.values())

        if sum(map(len, split.values())) != len(assigned):
            raise RuntimeError("Previous split contains overlapping IDs")

        if not assigned <= available:
            raise RuntimeError("Previous Objectron groups are missing")

        new_ids = available - assigned
        split["train"].update(new_ids)

        print("[OK] Original Objectron validation and test preserved")
        print(f"[OK] New training identities: {len(new_ids)}")

    hashes = defaultdict(list)
    for identity, paths in groups.items():
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest].append((identity, path))
    config = _resolve_feature_space(VIRSConfig())
    pipeline = create_virs_pipeline(config=config, preload_models=True)
    features, metadata, rejected = [], [], []
    for digest, entries in sorted(hashes.items()):
        identity, path = entries[0]
        if len({item[0] for item in entries}) > 1 or digest in known_hashes:
            for _, p in entries:
                rejected.append({"path": str(p), "reason": "duplicate_identity_conflict"})
            continue
        for _, p in entries[1:]:
            rejected.append({"path": str(p), "reason": "exact_duplicate"})
        result = pipeline.analyze(path.read_bytes(), ItemCategory.BICYCLE)
        if result.status != ProcessingStatus.PROCESSED:
            reason = str(result.status)
            rejected.append({"path": str(path), "reason": reason})
            print(f"[SKIP] {identity} {path.name} {reason}", flush=True)
            continue
        feature = result.features[0]
        vector = torch.tensor(feature.embedding, dtype=torch.float32)
        if (feature.model_id != config.embedding.model_id or
                vector.shape != (384,) or not torch.isfinite(vector).all() or
                vector.norm() <= 1e-12):
            raise RuntimeError(f"Invalid baseline descriptor: {path}")
        features.append(F.normalize(vector, dim=0))
        metadata.append({"instance_id": identity, "path": str(path), "sha256": digest,
                         "origin": "objectron"})
        print(f"[OK {len(features)}] {identity} {path.name}", flush=True)
    (run / "objectron_rejected.json").write_text(json.dumps(rejected, indent=2))
    print("Objectron rejection reasons:", dict(Counter(r["reason"] for r in rejected)))
    if not features:
        raise RuntimeError("No Objectron descriptors")
    X = torch.stack(features)
    torch.save({"features": X, "metadata": metadata,
                "split": {k: sorted(v) for k, v in split.items()}},
               run / "objectron_features.pt")
    counts = Counter(m["instance_id"] for m in metadata)
    usable = {identity for identity, n in counts.items() if n >= 2}
    split = {k: v & usable for k, v in split.items()}
    for key, identities in split.items():
        if len(identities) < 2:
            raise RuntimeError(f"Too few multi-image Objectron IDs in {key}")
    return X, [m["instance_id"] for m in metadata], split


def subset(X, labels, identities):
    indices = [i for i, label in enumerate(labels) if label in identities]
    return X[indices], [labels[i] for i in indices]


@torch.no_grad()
def evaluate(X, labels, weight):
    z = F.normalize(F.linear(X, weight), dim=1)
    scores = z @ z.T
    indexes = {label: i for i, label in enumerate(sorted(set(labels)))}
    ids = torch.tensor([indexes[label] for label in labels])
    same = ids[:, None] == ids[None, :]
    diagonal = torch.eye(len(ids), dtype=torch.bool)
    positive = scores[same & ~diagonal]
    negative = scores[~same]
    scores.fill_diagonal_(-float("inf"))
    ranks, ap = [], []
    for i in range(len(ids)):
        order = scores[i].argsort(descending=True)
        order = order[order != i]
        relevant = ids[order] == ids[i]
        if not relevant.any():
            continue
        ranks.append((float(relevant[0]), float(relevant[:5].any())))
        precision = relevant.float().cumsum(0) / torch.arange(1, len(relevant) + 1)
        ap.append(float(precision[relevant].mean()))
    if not ap or not negative.numel():
        raise ValueError("Evaluation requires multiple identities with positive pairs")
    return {"queries": len(ap), "rank1": sum(a for a, _ in ranks) / len(ap),
            "rank5": sum(b for _, b in ranks) / len(ap), "mAP": sum(ap) / len(ap),
            "positive_mean": float(positive.mean()), "negative_mean": float(negative.mean())}


def contrastive_loss(z, ids):
    z = F.normalize(z, dim=1)
    logits = z @ z.T / 0.10
    diagonal = torch.eye(len(ids), dtype=torch.bool)
    positives = (ids[:, None] == ids[None, :]) & ~diagonal
    valid = positives.any(dim=1)
    log_prob = logits - torch.logsumexp(
        logits.masked_fill(diagonal, -float("inf")), dim=1, keepdim=True)
    return -(log_prob.masked_fill(~positives, 0).sum(dim=1)[valid] /
             positives.sum(dim=1)[valid]).mean()


def train(X, labels, initial, validation, epochs):
    model = torch.nn.Linear(384, 128, bias=False)
    with torch.no_grad():
        model.weight.copy_(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    rng = random.Random(SEED)

    def validate(weight):
        metrics = {name: evaluate(x, y, weight) for name, (x, y) in validation.items()}
        return sum(m["mAP"] for m in metrics.values()) / len(metrics), metrics

    best = initial.clone()
    best_score, _ = validate(best)
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        # Cap positives per identity per epoch so eight-frame clips do not dominate.
        indices, y = [], []
        for i, (_, members) in enumerate(sorted(groups.items())):
            chosen = rng.sample(members, min(4, len(members)))
            indices.extend(chosen)
            y.extend([i] * len(chosen))
        optimizer.zero_grad()
        loss = contrastive_loss(model(X[indices]), torch.tensor(y))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        score, metrics = validate(model.weight)
        print(f"Epoch {epoch:03d}/{epochs} | Loss={loss.item():.4f} | "
              f"OLX mAP={metrics['OLX']['mAP']:.4f} | "
              f"Objectron mAP={metrics['Objectron']['mAP']:.4f}", flush=True)
        if score > best_score + 1e-6:
            best, best_score, best_epoch = model.weight.detach().clone(), score, epoch
    return best, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path,
                        default=Path("runs/items/reid_exp01_20261222_155457"))
    parser.add_argument("--objectron", type=Path,
                        default=Path("datasets/items/bicycle/objectron_pilot"))
    parser.add_argument("--objectron-split-from", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    active = Path("models/items/embedding/bicycle_reid_projection_v1.pt")
    prior = load(args.reference_run / "findway_bicycle_reid_v2_real.pt")
    cache = load(args.reference_run / "baseline_features.pt")
    old_meta = cache["metadata"]
    old_X = F.normalize(cache["features"].float(), dim=1)
    if old_X.ndim != 2 or old_X.shape != (len(old_meta), 384) or not torch.isfinite(old_X).all():
        raise RuntimeError("Invalid cached OLX descriptors")
    old_y = [canonical_id(m["instance_id"]) for m in old_meta]
    old_split = {name: {canonical_id(v) for v in prior[f"{name}_ids"]}
                 for name in ("training", "validation", "test")}
    old_split["train"] = old_split.pop("training")
    assigned = set()
    counts = Counter(old_y)
    for name, ids in old_split.items():
        if not ids or assigned & ids or any(counts[i] < 2 for i in ids):
            raise RuntimeError(f"Original OLX split invalid or changed: {name}")
        assigned |= ids
    active_checkpoint = load(active)
    initial = active_checkpoint["state_dict"]["projection.weight"].float()
    if initial.shape != (128, 384) or not torch.isfinite(initial).all():
        raise RuntimeError("Unexpected production projection")
    # Current production model is compatible with the original OLX reference protocol,
    # provided its training did not include that protocol's validation/test IDs.
    active_train = {canonical_id(v) for v in active_checkpoint.get("training_ids", [])}
    if active_train & (old_split["validation"] | old_split["test"]):
        raise RuntimeError("Production training IDs overlap the original OLX holdout")
    run = Path("runs/items") / datetime.now().strftime("reid_multiview_%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=False)
    known_hashes = {m["sha256"] for m in old_meta if isinstance(m.get("sha256"), str)}
    obj_X, obj_y, obj_split = extract_objectron(args.objectron, run, known_hashes, args.objectron_split_from)
    if set(old_y) & set(obj_y):
        raise RuntimeError("OLX / Objectron ID collision")
    datasets = {}
    for key in ("train", "validation", "test"):
        datasets[key] = {"OLX": subset(old_X, old_y, old_split[key]),
                         "Objectron": subset(obj_X, obj_y, obj_split[key])}
        print(f"=== {key.upper()} ===")
        for domain, (x, y) in datasets[key].items():
            print(f"{domain}: {len(x)} images / {len(set(y))} IDs")
    train_old, labels_old = datasets["train"]["OLX"]
    train_obj, labels_obj = datasets["train"]["Objectron"]
    weight, epoch = train(torch.cat((train_old, train_obj)), labels_old + labels_obj,
                          initial, datasets["validation"], args.epochs)
    report = {"best_epoch": epoch, "seed": SEED,
              "reference_run": str(args.reference_run),
              "production_sha256": hashlib.sha256(active.read_bytes()).hexdigest(),
              "splits": {domain: {split: sorted(set(datasets[split][domain][1]))
                                  for split in datasets} for domain in ("OLX", "Objectron")},
              "results": {}}
    for model_name, w in (("production", initial), ("multiview", weight)):
        report["results"][model_name] = {
            domain: evaluate(x, y, w) for domain, (x, y) in datasets["test"].items()}
    output = run / "bicycle_reid_projection.pt"
    torch.save({
        "model_id": "findway_bicycle_reid_v1",
        "architecture": "linear_projection", "input_dimensions": 384, "output_dimensions": 128,
        "detector": "items_yolov8n", "backbone": "items_dinov2_vits14",
        "state_dict": {"projection.weight": weight.cpu()}, "experimental": True,
        "best_epoch": epoch, "seed": SEED,
        "training_ids": sorted(set(labels_old + labels_obj)),
        "validation_ids": sorted(old_split["validation"] | obj_split["validation"]),
        "test_ids": sorted(old_split["test"] | obj_split["test"]),
        "test_metrics": report["results"]["multiview"],
    }, output)
    (run / "results.json").write_text(json.dumps(report, indent=2))
    print("\n=== FINAL TEST RESULTS ===")
    print(json.dumps(report["results"], indent=2))
    print("Best epoch:", epoch)
    print("Checkpoint:", output)
    print("Production weights and manifest unchanged.")


if __name__ == "__main__":
    main()
