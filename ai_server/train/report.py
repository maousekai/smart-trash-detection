"""Select verified checkpoints on validation only, then score the untouched test set."""
import json

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from ai_server.scratch import NAMES, OUT, SIZE, build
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


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def select(rows, summary, device, folder=OUT):
    from ai_server.train.compare import evaluate

    pairs = {name: read_pair(folder, name, summary["manifest_sha256"]) for name in NAMES}
    config = pairs[NAMES[0]][0]["config"]
    if any(report["config"] != config for report, _ in pairs.values()):
        raise ValueError("Train both models with identical settings before selection")
    val = load_split(rows, "val")
    for name, (report, net) in pairs.items():
        metrics, probs = evaluate(net.to(device), val, device, config["batch"])
        if not np.isclose(metrics["macro_f1"], report["validation_macro_f1"], atol=1e-5):
            raise ValueError(f"{name}: cannot reproduce validation score")
        report["calibration"] = calibrate(val[1], probs)
    winner = max(NAMES, key=lambda name: pairs[name][0]["validation_macro_f1"])
    test = load_split(rows, "test")
    labels = list(LABELS)
    for name, (report, net) in pairs.items():
        metrics, probs = evaluate(net, test, device, config["batch"])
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
        "architecture", "manifest_sha256", "checkpoint_sha256", "validation_macro_f1", "calibration")})
    from ai_server.train.plots import render
    render(folder)
    print(f"Selected {winner} by validation macro-F1")
