"""GPU training for two Claude-family/GLM neural specialists on fixed data splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from run_glm_drift import MODELS, key, style_features

SEED = 53
BATCH = 20
MAX_LEN = 256
DEVICE = "cuda"


def load_frames(root, pool_per_model):
    official = pd.read_csv(root / "train_split.csv", dtype={"id": str})
    valid = pd.read_csv(root / "validation_split.csv", dtype={"id": str})
    assert not set(official.prompt_id) & set(valid.prompt_id)
    official = official[official.model.isin(MODELS) | official.model.str.startswith("claude-")].copy()
    pool = pd.read_parquet(root.parent / "data/ntl_open_pool.parquet",
                           columns=["model", "prompt_canon", "text"])
    pool = pool[pool.model.isin(set(official.model))].dropna().drop_duplicates("text").copy()
    blocked = set(pd.concat([official, valid]).text.map(key))
    pool = pool[~pool.text.map(key).isin(blocked)]
    pool = pool.sample(frac=1, random_state=SEED).drop_duplicates(["prompt_canon", "model"])
    pool = pool.groupby("model", group_keys=False).head(pool_per_model).copy()
    official["is_pool"] = False
    pool["is_pool"] = True
    data = pd.concat([official, pool], ignore_index=True)
    y = data.model.isin(MODELS).to_numpy(copy=True)
    masks = data.is_pool.to_numpy()
    fit, dev = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                    .split(official, groups=official.prompt_id))
    fit = np.r_[fit, np.flatnonzero(masks)]
    return data, valid, y, masks, fit, dev


def weights(labels, domains):
    w = np.empty(len(labels), np.float32)
    for domain in [False, True]:
        for label in [False, True]:
            match = (labels == label) & (domains == domain)
            w[match] = len(labels) / (4 * match.sum())
    return w


def groups(lengths, indices, rng=None):
    order = indices[np.argsort(lengths[indices], kind="stable")]
    batch = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    if rng is not None:
        rng.shuffle(batch)
    return batch


def balanced_loss(scores, y):
    loss = np.logaddexp(0, scores) - scores * y
    return float((loss[y].mean() + loss[~y].mean()) / 2)


def fit_mlp(features, y, masks, fit, dev, out):
    scaler = StandardScaler().fit(features[fit])
    x = torch.as_tensor(scaler.transform(features).clip(-6, 6), dtype=torch.float32, device=DEVICE)
    target = torch.as_tensor(y, dtype=torch.float32, device=DEVICE)
    sample_weight = torch.empty(len(y), device=DEVICE)
    sample_weight[fit] = torch.as_tensor(weights(y[fit], masks[fit]), device=DEVICE)
    model = nn.Sequential(nn.Dropout(.20), nn.Linear(x.shape[1], 96), nn.GELU(),
                          nn.LayerNorm(96), nn.Dropout(.35), nn.Linear(96, 1)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.03)
    rng = np.random.default_rng(SEED)
    best = (float("inf"), None)
    for epoch in range(24):
        model.train()
        order = rng.permutation(fit)
        for idx in np.array_split(order, max(1, len(order) // 64)):
            logits = model(x[idx]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, target[idx], weight=sample_weight[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = balanced_loss(model(x[dev]).flatten().cpu().numpy(), y[dev])
        if loss < best[0]:
            best = (loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"MLP epoch {epoch + 1}: internal dev balanced loss {loss:.4f}", flush=True)
    model.load_state_dict(best[1])
    torch.save({"state": best[1], "mean": torch.as_tensor(scaler.mean_),
                "scale": torch.as_tensor(scaler.scale_)}, out / "mlp_head.pt")
    with torch.no_grad():
        return model(x[len(y):]).flatten().cpu().numpy(), best[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true",
                        help="Restart AdamW from the saved binary delta at one quarter learning rate.")
    parser.add_argument("--pool-per-model", type=int, default=180)
    parser.add_argument("--deberta-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    root = Path.cwd()
    output = args.output or (root / "low_lr" if args.resume else root)
    output.mkdir(parents=True, exist_ok=True)
    data, valid, y, masks, fit, dev = load_frames(root, args.pool_per_model)
    print(f"Training on {len(fit)} rows, including {masks[fit].sum()} pool rows", flush=True)
    checkpoint = root.parent / "deberta120k/run3/best_acc"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True).to(DEVICE)
    texts = pd.concat([data.text, valid.text], ignore_index=True).fillna("").tolist()
    tokens = tokenizer(texts, truncation=True, max_length=MAX_LEN,
                       return_token_type_ids=False)
    lengths = np.array([len(sequence) for sequence in tokens["input_ids"]])

    def batch(ids):
        block = [{field: values[i] for field, values in tokens.items()} for i in ids]
        return {k: v.to(DEVICE) for k, v in tokenizer.pad(
            block, padding=True, pad_to_multiple_of=8, return_tensors="pt").items()}

    @torch.no_grad()
    def inference(ids, embeddings=False):
        model.eval()
        output = np.zeros((len(ids), 2 * model.config.hidden_size) if embeddings else len(ids),
                          dtype=np.float32)
        for local in groups(lengths[ids], np.arange(len(ids))):
            b = batch(ids[local])
            with torch.autocast(DEVICE, dtype=torch.float16):
                hidden = model.deberta(**b).last_hidden_state
                if embeddings:
                    mask = b["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(1) / mask.sum(1)
                    z = torch.cat((hidden[:, 0], pooled), dim=1)
                else:
                    z = model.classifier(model.pooler(hidden)).flatten()
            output[local] = z.float().cpu().numpy()
        return output

    if args.resume:
        scores = pd.read_csv(root / "neural_scores.csv", dtype={"id": str})
        assert np.array_equal(scores.id, valid.id)
        mlp_dev = json.loads((root / "neural_receipt.json").read_text())["mlp_dev_loss"]
    elif args.deberta_only:
        mlp_dev = None
        scores = pd.DataFrame({"id": valid.id})
    else:
        embedding = inference(np.arange(len(texts)), embeddings=True)
        print(f"extracted contextual features {embedding.shape}", flush=True)
        features = np.column_stack([embedding, style_features(texts)])
        mlp, mlp_dev = fit_mlp(features, y, masks, fit, dev, output)
        scores = pd.DataFrame({"id": valid.id, "mlp": mlp})
        scores.to_csv(output / "neural_scores.csv", index=False)

    model.classifier = nn.Linear(model.classifier.in_features, 1).to(DEVICE)
    model.requires_grad_(False)
    model.deberta.encoder.layer[-2:].requires_grad_(True)
    model.pooler.requires_grad_(True)
    model.classifier.requires_grad_(True)
    if args.resume:
        saved = torch.load(root / "deberta_binary_delta.pt", map_location="cpu", weights_only=True)
        expected = {k for k, v in model.named_parameters() if v.requires_grad}
        if set(saved) != expected:
            raise ValueError("Saved parameter names do not match the binary checkpoint")
        model.load_state_dict(saved, strict=False)
    lr_factor = 0.25 if args.resume else 1.0
    opt = torch.optim.AdamW([
        {"params": model.deberta.encoder.layer[-2:].parameters(), "lr": 2e-5 * lr_factor},
        {"params": list(model.pooler.parameters()) + list(model.classifier.parameters()),
         "lr": 1e-4 * lr_factor},
    ], weight_decay=.02)
    gradient_scaler = torch.amp.GradScaler("cuda")
    target = torch.as_tensor(y, device=DEVICE, dtype=torch.float32)
    weight = torch.empty(len(y), device=DEVICE)
    weight[fit] = torch.as_tensor(weights(y[fit], masks[fit]), device=DEVICE)
    rng = np.random.default_rng(SEED + (1 if args.resume else 0))
    best = balanced_loss(inference(dev), y[dev]) if args.resume else float("inf")
    history = []
    if args.resume:
        history.append({"epoch": 0, "internal_balanced_loss": best})
        print(f"resume checkpoint: internal dev balanced loss {best:.4f}", flush=True)
    for epoch in range(3):
        model.train()
        model.deberta.encoder.layer[:-2].eval()
        model.deberta.embeddings.eval()
        for idx in groups(lengths, fit, rng):
            b = batch(idx)
            with torch.autocast(DEVICE, dtype=torch.float16):
                hidden = model.deberta(**b).last_hidden_state
                h = model.dropout(model.pooler(hidden))
                logits = model.classifier(h).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, target[idx], weight=weight[idx])
            opt.zero_grad(set_to_none=True)
            gradient_scaler.scale(loss).backward()
            gradient_scaler.step(opt)
            gradient_scaler.update()
        metric = balanced_loss(inference(dev), y[dev])
        print(f"DeBERTa epoch {epoch + 1}: internal dev balanced loss {metric:.4f}", flush=True)
        history.append({"epoch": epoch + 1, "internal_balanced_loss": metric})
        if args.resume:
            scores[f"deberta_lr_epoch_{epoch + 1}"] = inference(np.arange(len(y), len(texts)))
        if metric < best:
            best = metric
            trained = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
            torch.save(trained, output / "deberta_binary_delta.pt")
            scores["deberta"] = (scores[f"deberta_lr_epoch_{epoch + 1}"] if args.resume else
                                 inference(np.arange(len(y), len(texts))))
        scores.to_csv(output / "neural_scores.csv", index=False)
        pd.DataFrame(history).to_csv(output / "epoch_history.csv", index=False)
    (output / "neural_receipt.json").write_text(json.dumps({
        "official_fit": int((~masks[fit]).sum()), "official_dev": len(dev),
        "pool_fit": int(masks[fit].sum()), "max_tokens": MAX_LEN, "mlp_dev_loss": mlp_dev,
        "deberta_dev_loss": best, "base_checkpoint": str(checkpoint),
        "resumed": args.resume, "encoder_learning_rate": 2e-5 * lr_factor,
        "head_learning_rate": 1e-4 * lr_factor,
    }, indent=2))


if __name__ == "__main__":
    main()
