"""Train two fresh CNNs, select by validation macro-F1, then evaluate on test."""
import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from ai_server.scratch import NAMES, OUT, SIZE, build, normalize
from ai_server.taxonomy import LABELS
from ai_server.train.prepare import SEED
from ai_server.train.samples import augment, balanced_indices, load_split, manifest, sha256


@torch.inference_mode()
def evaluate(net, data, device, batch):
    net.eval()
    images, targets = data
    logits = torch.cat([net(normalize(x.to(device))).cpu() for x in images.split(batch)])
    preds = logits.argmax(1)
    metrics = dict(loss=nn.functional.cross_entropy(logits, targets).item(),
                   accuracy=(preds == targets).float().mean().item(),
                   macro_f1=float(f1_score(targets.numpy(), preds.numpy(), average="macro",
                                           labels=range(len(LABELS)), zero_division=0)))
    return metrics, logits.softmax(1)


@torch.no_grad()
def update_average(average, model, decay):
    """Smooth floating-point weights and BN statistics. Copy counters exactly."""
    source = model.state_dict()
    for key, value in average.state_dict().items():
        if value.is_floating_point():
            value.lerp_(source[key], 1 - decay)
        else:
            value.copy_(source[key])


def train(name, train_data, val_data, config, device, folder=OUT, resume=None):
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    net = build(name).to(device, memory_format=torch.channels_last)
    average = deepcopy(net).eval().requires_grad_(False)
    step = 0
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"], weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])
    images, targets = train_data
    history = []
    best = -1
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.pt"
    start_epoch = 1
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if (saved["config"] != config or saved["architecture"] != name
                or saved["labels"] != list(LABELS)):
            raise ValueError("Resume requires the same dataset, model and training settings")
        net.load_state_dict(saved["model"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        step, history = saved["step"], saved["history"]
        start_epoch = saved["epoch"] + 1
        best_state = saved["best"]
        best_epoch, best = best_state["best_epoch"], best_state["validation_macro_f1"]
        torch.save(best_state, path)
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device=device)
        print(f"Resuming {name} after epoch {start_epoch - 1}", flush=True)
    checkpoints = folder / "checkpoints" / name
    checkpoints.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, config["epochs"] + 1):
        start = time.monotonic()
        net.train()
        loss_sum = correct = 0
        order = balanced_indices(targets, rng)
        for ids in order.split(config["batch"]):
            x = normalize(images[ids].to(device))
            x = augment(x, rng, config["flip"], config["brightness"], config["shift"],
                        config["degrees"], config["zoom"])
            y = targets[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x.contiguous(memory_format=torch.channels_last))
            loss = nn.functional.cross_entropy(logits, y, label_smoothing=config["smoothing"])
            loss.backward()
            optimizer.step()
            step += 1
            update_average(average, net, min(config["ema"], 1 - 1 / step))
            loss_sum += loss.item() * len(ids)
            correct += (logits.detach().argmax(1) == y).sum().item()
        schedule.step()
        metrics, _ = evaluate(average, val_data, device, config["batch"])
        history.append(dict(epoch=epoch, train_loss=loss_sum / len(order),
                            train_accuracy=correct / len(order), val=metrics))
        score = metrics["macro_f1"]
        if score > best:
            best, best_epoch = score, epoch
            best_state = dict(architecture=name, labels=list(LABELS), config=config,
                              manifest_sha256=config["manifest_sha256"], best_epoch=epoch,
                              validation_macro_f1=best, state_dict=deepcopy(average.state_dict()))
            torch.save(best_state, path)
        if epoch % 2 == 0:
            snapshot = dict(architecture=name, labels=list(LABELS), config=config,
                            epoch=epoch, step=step, history=history, best=best_state,
                            model=net.state_dict(), average=average.state_dict(),
                            optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                            torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
            dest = checkpoints / f"epoch_{epoch:02d}.pt"
            torch.save(snapshot, dest.with_suffix(".tmp"))
            dest.with_suffix(".tmp").replace(dest)
        print(f"{name} {epoch} train={correct/len(order):.3f} val_F1={score:.4f} "
              f"{time.monotonic()-start:.1f}s", flush=True)
    report = dict(architecture=name, labels=list(LABELS), config=config,
                  manifest_sha256=config["manifest_sha256"], checkpoint_sha256=sha256(path),
                  parameters=sum(p.numel() for p in net.parameters()), best_epoch=best_epoch,
                  validation_macro_f1=best, history=history)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", choices=NAMES)
    mode.add_argument("--select", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--flip", type=float, default=.5)
    parser.add_argument("--brightness", type=float, default=.15)
    parser.add_argument("--shift", type=int, default=4)
    parser.add_argument("--degrees", type=float, default=15)
    parser.add_argument("--zoom", type=float, default=.12)
    parser.add_argument("--smoothing", type=float, default=.03)
    parser.add_argument("--ema", type=float, default=.98)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--resume", type=Path, help="Continue a periodic checkpoint with --model")
    args = parser.parse_args()
    if args.resume and not args.model:
        parser.error("--resume requires --model")
    if not (args.epochs > 0 and args.batch >= 2 and 0 < args.lr < 1 and
            0 <= args.flip <= 1 and 0 <= args.brightness <= 1 and 0 <= args.shift < SIZE
            and 0 <= args.degrees <= 180 and 0 <= args.zoom < 1
            and 0 <= args.smoothing < 1 and 0 <= args.ema < 1):
        parser.error("Invalid epoch, batch, learning rate or augmentation setting")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    rows, summary = manifest()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.select:
        config = {k: v for k, v in vars(args).items() if k not in ("model", "select", "output", "resume")}
        config.update(seed=SEED, manifest_sha256=summary["manifest_sha256"],
                      size=SIZE, pretrained=False)
        train_data, val_data = load_split(rows, "train"), load_split(rows, "val")
        for name in ([args.model] if args.model else NAMES):
            train(name, train_data, val_data, config, device, args.output, args.resume)
    if not args.model:
        from ai_server.train.report import select
        select(rows, summary, device, args.output)


if __name__ == "__main__":
    main()
