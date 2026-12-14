"""Render the comparison from measured results without requiring a GPU."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ai_server.scratch import NAMES, OUT
from ai_server.taxonomy import LABELS

TITLES = ("ResNet-18", "MobileNetV3-Small")
COLORS = ("#006b83", "#b34a18")


def save(fig, folder, filename):
    fig.tight_layout(pad=1.8)
    fig.savefig(folder / filename, dpi=145, bbox_inches="tight")
    plt.close(fig)


def render(folder=OUT):
    def read(name):
        return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    reports = [read(name) for name in NAMES]
    dataset = read("dataset")
    if any(r["manifest_sha256"] != dataset["manifest_sha256"] for r in reports):
        raise ValueError("Cannot plot results from different manifests")
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "parameters", "best_epoch", "validation_macro_f1",
                         "test_accuracy", "test_macro_f1", "test_macro_precision", "test_macro_recall"])
        for r in reports:
            macro = r["test_report"]["macro avg"]
            writer.writerow([r["architecture"], r["parameters"], r["best_epoch"],
                             r.get("validation", {}).get("macro_f1", r["validation_macro_f1"]),
                             r["test_accuracy"], r["test_macro_f1"],
                             macro["precision"], macro["recall"]])
    labels = list(LABELS.values())
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    vmax = max(np.max(r["confusion_matrix"]) for r in reports)
    for ax, report, title in zip(axes, reports, TITLES):
        matrix = np.array(report["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center",
                    color="white" if count > vmax * .55 else "black")
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set(title=title, ylabel="Nhãn thật", xlabel="Nhãn dự đoán")
    fig.suptitle("Ma trận nhầm lẫn trên tập test • số ảnh", fontsize=15)
    save(fig, folder, "confusion.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for col, (report, title) in enumerate(zip(reports, TITLES)):
        epochs = report["history"]
        for row, metric in enumerate(("accuracy", "loss")):
            ax = axes[row, col]
            x = [e["epoch"] for e in epochs]
            ax.plot(x, [e["train_" + metric] for e in epochs], label="Train", color=COLORS[0])
            ax.plot(x, [e["val"][metric] for e in epochs], label="Validation", color=COLORS[1])
            ax.axvline(report["best_epoch"], ls=":", color="gray", label="Epoch được chọn")
            ax.set(ylabel=metric.capitalize(), xlabel="Epoch")
            if row == 0:
                ax.set_title(title)
                ax.legend(fontsize=8)
    save(fig, folder, "curves.png")

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    for i, (r, title) in enumerate(zip(reports, TITLES)):
        macro = r["test_report"]["macro avg"]
        values = [r["test_accuracy"], macro["precision"], macro["recall"], r["test_macro_f1"]]
        for ax, scores in zip(axes, (values, [r["test_report"][k]["f1-score"] for k in LABELS])):
            bars = ax.bar(np.arange(len(scores)) + (i - .5) * .38, scores, .38,
                          label=title, color=COLORS[i])
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
            ax.set_ylim(0, 1.13)
    axes[0].set_xticks(range(4), ["Accuracy", "Macro precision", "Macro recall", "Macro F1"])
    axes[0].set_title("So sánh trên tập test")
    axes[0].legend(ncol=2, loc="upper center")
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set_title("F1 theo từng lớp")
    save(fig, folder, "comparison.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    split = dataset["split_by_label"]
    train = [split[k]["train"] for k in LABELS]
    for i, (counts, label) in enumerate(((train, "Mẫu train trước cân bằng"),
                                        ([sum(train) // len(labels)] * len(labels), "Lượt lấy mẫu mỗi epoch"))):
        bars = ax.bar(np.arange(len(labels)) + (i - .5) * .38, counts, .38,
                      label=label, color=COLORS[i])
        ax.bar_label(bars, padding=2, fontsize=9)
    ax.set_xticks(range(len(labels)), labels)
    ax.legend()
    ax.set_title("Cân bằng dữ liệu huấn luyện • giữ nguyên validation và test")
    ax.margins(y=.12)
    save(fig, folder, "balance.png")


if __name__ == "__main__":
    render()
