"""Select verified checkpoints on validation only, then score the untouched test set."""
import json

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from ai_server.scratch import NAMES, OUT, SIZE, build, combine_views, normalize, view_logits
from ai_server.taxonomy import LABELS
from ai_server.train.samples import load_split, sha256


def read_pair(folder, name, digest):
    path = folder / f"{name}.pt"
    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256(path) != report["checkpoint_sha256"]:
        raise ValueError(f"{name}: checkpoint hash differs from report")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("config", "best_epoch", "validation_macro_f1"):
        if checkpoint[key] != report[key]:
            raise ValueError(f"{name}: mismatched {key}")
    for record in (report, checkpoint):
        if (record["architecture"] != name or record["labels"] != list(LABELS)
                or record["manifest_sha256"] != digest
                or record["config"]["manifest_sha256"] != digest
                or record["config"]["pretrained"] is not False or record["config"]["size"] != SIZE):
            raise ValueError(f"{name}: incompatible checkpoint, labels or manifest")
    net = build(name)
    net.load_state_dict(checkpoint["state_dict"])
    return report, net.eval()


def calibrate(truth, probabilities):
    """Find a high-confidence display tier using validation predictions only."""
    scores, preds = probabilities.max(1)
    for percent in range(60, 101):
        threshold = percent / 100
        accept = scores >= threshold
        count = int(accept.sum())
        if count < 30:
            continue
        precision = float((truth[accept] == preds[accept]).float().mean())
        if precision >= .90:
            return dict(threshold=threshold, accepted=count, total=len(truth), precision=precision)
    return dict(threshold=None, accepted=0, total=len(truth), precision=None)


@torch.inference_mode()
def collect_logits(net, images, device, batch, views):
    net.eval()
    # Bound peak memory independently of how many views are enabled.
    parts = images.split(max(1, batch // views))
    return torch.cat([view_logits(net, normalize(x.to(device)), views).cpu()
                      for x in parts], dim=1)


def scores(truth, probs):
    pred = probs.argmax(1)
    return {"accuracy": float((pred == truth).sum()) / len(truth),
            "macro_f1": float(f1_score(truth.numpy(), pred.numpy(), average="macro",
                                       labels=range(len(LABELS)), zero_division=0))}


def choose_policy(logits, truth, train_counts):
    """Maximize validation accuracy without sacrificing the single-view macro-F1."""
    counts = torch.tensor(train_counts, dtype=torch.float32)
    log_prior = (counts / counts.mean()).log()
    candidates = []
    for views in (1, 2, 6):
        for strength in (0., .5, 1.):
            policy = {"views": views, "prior_strength": strength,
                      "bias": (strength * log_prior).tolist()}
            metrics = scores(truth, combine_views(logits, policy))
            candidates.append({"policy": policy, **metrics})
    floor = candidates[0]["macro_f1"]
    eligible = [opt for opt in candidates if opt["macro_f1"] >= floor]
    best = max(eligible, key=lambda opt: (opt["accuracy"], opt["macro_f1"]))
    return best, candidates


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def select(rows, summary, device, folder=OUT):
    pairs = {name: read_pair(folder, name, summary["manifest_sha256"]) for name in NAMES}
    config = pairs[NAMES[0]][0]["config"]
    if any(report["config"] != config for report, _ in pairs.values()):
        raise ValueError("Train both models with identical settings before selection")
    val = load_split(rows, "val")
    train_counts = [summary["split_by_label"][key]["train"] for key in LABELS]
    for name, (report, net) in pairs.items():
        logits = collect_logits(net.to(device), val[0], device, config["batch"], 6)
        best, candidates = choose_policy(logits, val[1], train_counts)
        if not np.isclose(candidates[0]["macro_f1"], report["validation_macro_f1"], atol=1e-5):
            raise ValueError(f"{name}: cannot reproduce validation score")
        report["validation_candidates"] = candidates
        report["inference"] = best["policy"]
        report["validation"] = {"accuracy": best["accuracy"], "macro_f1": best["macro_f1"]}
        report["calibration"] = calibrate(val[1], combine_views(logits, best["policy"]))
    winner = max(NAMES, key=lambda name: pairs[name][0]["validation"]["macro_f1"])
    test = load_split(rows, "test")
    labels = list(LABELS)
    for name, (report, net) in pairs.items():
        policy = report["inference"]
        logits = collect_logits(net, test[0], device, config["batch"], policy["views"])
        probs = combine_views(logits, policy)
        metrics = scores(test[1], probs)
        truth = test[1].numpy()
        predicted = probs.argmax(1).numpy()
        indices = list(range(len(labels)))
        report.update(test_accuracy=metrics["accuracy"], test_macro_f1=metrics["macro_f1"],
                      test_report=classification_report(truth, predicted, labels=indices,
                                                       target_names=labels, output_dict=True,
                                                       zero_division=0),
                      confusion_matrix=confusion_matrix(truth, predicted, labels=indices).tolist())
        write_json(folder / f"{name}.json", report)
        print(name, metrics, report["calibration"])
    write_json(folder / "dataset.json", summary)
    selected = pairs[winner][0]
    write_json(folder / "selected.json", {k: selected[k] for k in (
        "architecture", "manifest_sha256", "checkpoint_sha256", "validation_macro_f1", "validation", "inference", "calibration")})
    from ai_server.train.plots import render
    render(folder)
    print(f"Selected {winner} by validation macro-F1")
