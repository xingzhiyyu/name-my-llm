"""High-rate external GLM training followed by official-only style adaptation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = ["glm-5.3", "glm-5.3-flash"]
ADAPT_RATES = [(2e-5, 1e-4), (6e-6, 3e-5), (2e-6, 1e-5)]
EPOCHS_PER_RATE = 4
ROOT = Path.cwd()
DEVICE = "cuda"
USE_BF16 = False
MICRO_BATCH = 24


class Encoded:
    def __init__(self, frame, tokenizer, batch_size):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.tokens = tokenizer(frame.text.tolist(), truncation=True, max_length=256,
                                return_token_type_ids=False)
        self.labels = frame.model.eq(MODELS[1]).to_numpy(copy=True)
        self.order = np.argsort([len(t) for t in self.tokens["input_ids"]], kind="stable")

    def batches(self, random=None):
        chunks = [self.order[i:i + self.batch_size]
                  for i in range(0, len(self.order), self.batch_size)]
        if random is not None:
            random.shuffle(chunks)
        for idx in chunks:
            tokens = [{k: v[i] for k, v in self.tokens.items()} for i in idx]
            batch = self.tokenizer.pad(tokens, padding=True, pad_to_multiple_of=8,
                                       return_tensors="pt").to(DEVICE)
            y = torch.as_tensor(self.labels[idx], device=DEVICE, dtype=torch.long)
            yield idx, batch, y

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size


def initialize():
    torch.manual_seed(53)
    model = AutoModelForSequenceClassification.from_pretrained(
        ROOT / "base", local_files_only=True, num_labels=2,
        id2label=dict(enumerate(MODELS)), label2id={name: i for i, name in enumerate(MODELS)})
    model.deberta.embeddings.requires_grad_(False)
    model.deberta.encoder.layer[:-2].requires_grad_(False)
    return model.to(DEVICE)


def snapshot(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()
            if p.requires_grad}


def restore(model, path):
    values = torch.load(path, map_location="cpu", weights_only=True)
    if values.keys() != {name for name, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Unexpected parameters in delta")
    model.load_state_dict(values, strict=False)


def optimizer(model, encoder_lr, head_lr):
    return torch.optim.AdamW([
        {"params": list(model.deberta.encoder.layer[-2:].parameters()), "lr": encoder_lr},
        {"params": list(model.pooler.parameters()) + list(model.classifier.parameters()),
         "lr": head_lr},
    ], weight_decay=.02, foreach=False)


def train_epoch(model, data, opt, rng, phase, epoch, scheduler=None):
    model.train()
    model.deberta.embeddings.eval()
    model.deberta.encoder.layer[:-2].eval()
    total, correct = 0.0, 0
    params = [p for p in model.parameters() if p.requires_grad]
    for i, (_, x, y) in enumerate(data.batches(rng), 1):
        opt.zero_grad(set_to_none=True)
        tokens = x["input_ids"].shape[1]
        micro = min(len(y), max(MICRO_BATCH, int(MICRO_BATCH * (256 / tokens) ** 2)))
        for offset in range(0, len(y), micro):
            stop = offset + micro
            target = y[offset:stop]
            inputs = {name: value[offset:stop] for name, value in x.items()}
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=USE_BF16):
                logits = model(**inputs).logits
                loss = torch.nn.functional.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {phase} epoch {epoch} step {i}")
            (loss * (len(target) / len(y))).backward()
            total += loss.item() * len(target)
            correct += int(logits.detach().argmax(1).eq(target).sum())
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if i <= 3:
            bad = [name for name, p in model.named_parameters()
                   if p.requires_grad and not torch.isfinite(p).all()]
            if bad:
                raise RuntimeError(f"Nonfinite parameters after update {i}: {bad}")
        if scheduler is not None:
            scheduler.step()
        if i == 20 or i % 100 == 0:
            print(f"{phase} epoch {epoch} step {i}/{len(data)}", flush=True)
    return total / len(data.labels), correct / len(data.labels)


@torch.inference_mode()
def predict(model, encoded):
    model.eval()
    p = np.zeros(len(encoded.labels))
    for idx, x, _ in encoded.batches():
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=USE_BF16):
            logits = model(**x).logits
        p[idx] = logits.float().softmax(1)[:, 1].cpu().numpy()
    return p


def metrics(y, p):
    return {"loss": log_loss(y, p, labels=[False, True]),
            "correct": int(((p > .5) == y).sum()), "rows": len(y),
            "auc": roc_auc_score(y, p)}


def run_external(tokenizer, batch_size, epochs):
    frame = pd.read_csv(ROOT / "external.csv")
    encoded = Encoded(frame, tokenizer, batch_size)
    model = initialize()
    opt = optimizer(model, 5e-5, 2e-4)
    steps = epochs * len(encoded)
    warmup = max(1, steps // 20)

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / (steps - warmup)
        return .15 + .85 * (.5 + .5 * np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    history = []
    rng = np.random.default_rng(53)
    print(f"external: {len(frame)} rows, {epochs} passes, batch size {batch_size}", flush=True)
    for epoch in range(1, epochs + 1):
        loss, acc = train_epoch(model, encoded, opt, rng, "external", epoch, scheduler)
        history.append({"epoch": epoch, "training_loss": loss, "training_accuracy": acc})
        delta = snapshot(model)
        torch.save(delta, ROOT / f"external_epoch_{epoch}.pt")
        pd.DataFrame(history).to_csv(ROOT / "external_history.csv", index=False)
        print(json.dumps(history[-1]), flush=True)
    torch.save(delta, ROOT / "external.pt")


def adapt(model, data, name, callback):
    opt = optimizer(model, *ADAPT_RATES[0])
    rng = np.random.default_rng(57)
    for tier, (enc, head) in enumerate(ADAPT_RATES, 1):
        for block, lr in zip(opt.param_groups, (enc, head)):
            block["lr"] = lr
        for _ in range(EPOCHS_PER_RATE):
            train_epoch(model, data, opt, rng, name, tier)
        callback(tier)


def run_official(tokenizer, batch_size):
    official = pd.read_csv(ROOT / "official_train.csv", dtype={"id": str})
    test = pd.read_csv(ROOT / "official_test.csv", dtype={"id": str})
    assert set(official.prompt_id).isdisjoint(test.prompt_id)
    fit = Encoded(official[~official.adapt_dev], tokenizer, batch_size)
    dev = Encoded(official[official.adapt_dev], tokenizer, min(MICRO_BATCH, batch_size))
    full = Encoded(official, tokenizer, batch_size)
    evaluation = Encoded(test, tokenizer, min(MICRO_BATCH, batch_size))
    full_validation = pd.read_csv(ROOT / "validation_split.csv", dtype={"id": str})
    full_eval = Encoded(full_validation, tokenizer, min(MICRO_BATCH, batch_size))
    full_predictions = full_validation[["id", "prompt_id", "model"]].copy()
    history, final_metrics = [], []
    predictions = test[["id", "prompt_id", "model"]].copy()

    def report(name, model):
        p = predict(model, evaluation)
        predictions[name] = p
        row = {"variant": name, **metrics(evaluation.labels, p)}
        final_metrics.append(row)
        print(json.dumps(row), flush=True)

    for arm in ["external_plus_official", "official_only"]:
        model = initialize()
        if arm.startswith("external"):
            restore(model, ROOT / "external.pt")
            report("external_only", model)

        def observe(tier):
            row = {"arm": arm, "tier": tier, **metrics(dev.labels, predict(model, dev))}
            history.append(row)
            print("internal dev", json.dumps(row), flush=True)

        observe(0)
        adapt(model, fit, arm, observe)
        candidates = [row for row in history if row["arm"] == arm
                      and (arm.startswith("external") or row["tier"] > 0)]
        best = min(candidates, key=lambda row: row["loss"])["tier"]
        del model
        model = initialize()
        if arm.startswith("external"):
            restore(model, ROOT / "external.pt")

        def fixed_checkpoint(tier):
            # Official validation results are diagnostic. Selection already happened.
            report(f"{arm}_tier_{tier}", model)
            if tier == best:
                torch.save(snapshot(model), ROOT / f"{arm}_selected.pt")
                full_predictions[arm] = predict(model, full_eval)

        if best == 0:
            torch.save(snapshot(model), ROOT / f"{arm}_selected.pt")
            full_predictions[arm] = predict(model, full_eval)
        adapt(model, full, arm, fixed_checkpoint)
        final_metrics.append({"variant": f"{arm}_selected",
                              "selected_tier": best, **metrics(evaluation.labels,
                              predictions["external_only" if best == 0 else f"{arm}_tier_{best}"])})
        del model
    predictions.to_csv(ROOT / "official_predictions.csv", index=False)
    full_predictions.to_csv(ROOT / "validation_full_scores.csv", index=False)
    pd.DataFrame(history).to_csv(ROOT / "official_dev_history.csv", index=False)
    pd.DataFrame(final_metrics).to_csv(ROOT / "official_metrics.csv", index=False)


def main():
    global USE_BF16, MICRO_BATCH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["external", "official"])
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--micro-batch", type=int, default=24)
    args = parser.parse_args()
    USE_BF16 = args.bf16
    MICRO_BATCH = args.micro_batch
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "base", use_fast=False, local_files_only=True)
    if args.phase == "external":
        run_external(tokenizer, args.batch_size, args.epochs)
    else:
        run_official(tokenizer, args.batch_size)


if __name__ == "__main__":
    main()
