"""AB01. ModernBERT-large S2E6 alone, raw logits argmax, no postprocessing."""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

MBERT_MAX_LEN = 512
MBERT_BATCH_SIZE = 16


def predict_modernbert_logits(texts, model_dir: Path, target_classes: list[str]) -> np.ndarray:
    """FP32 SDPA inference for ModernBERT-large (395M, ~2.2 GiB VRAM on T4, zero FP16 overflow risk)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = MBERT_BATCH_SIZE if device.type != "cpu" else 4
    print(f"Loading ModernBERT-large from {model_dir} on {device} (dtype=float32, bs={batch_size})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    print(
        f"Loaded ModernBERT-large cleanly (pooling={getattr(model.config, 'classifier_pooling', 'unknown')}, "
        f"num_labels={model.config.num_labels})",
        flush=True,
    )

    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=MBERT_MAX_LEN,
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )["input_ids"]
    order = np.argsort([len(s) for s in encoded])
    pad_id = tokenizer.pad_token_id

    logits_out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            idx = order[start : start + batch_size]
            seqs = [encoded[i] for i in idx]
            max_l = max(len(s) for s in seqs)
            max_l = ((max_l + 7) // 8) * 8
            input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            for r_i, s in enumerate(seqs):
                l = len(s)
                input_ids[r_i, :l] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[r_i, :l] = 1
            out = model(input_ids=input_ids, attention_mask=attn_mask)
            logits_out[idx] = out.logits.float().cpu().numpy()

    print(f"ModernBERT-large inference done on {len(texts)} rows in {time.time() - t0:.1f}s", flush=True)

    labels_path = model_dir / "labels.json"
    if labels_path.is_file():
        model_classes = json.loads(labels_path.read_text())
    else:
        id2label = model.config.id2label
        model_classes = [id2label[i] if i in id2label else id2label[str(i)] for i in range(model.config.num_labels)]

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    col_perm = [model_classes.index(c) for c in target_classes]
    return logits_out[:, col_perm]




def predict(test, model_dir):
    labels = json.loads((model_dir / "labels.json").read_text())
    assert len(set(labels)) == len(labels) == 18 and test.id.is_unique and len(test)
    logits = predict_modernbert_logits(test.text.tolist(), model_dir, labels)
    assert logits.shape == (len(test), 18) and np.isfinite(logits).all()
    return pd.DataFrame({"id": test.id, "model": np.asarray(labels)[logits.argmax(axis=1)]})


def main():
    root = Path("/kaggle/input")
    model_dir = next(root.rglob("name-that-llm-modernbert-large-s2e6"))
    test = pd.read_csv(next(root.rglob("test.csv")), dtype=str, keep_default_na=False)
    sub = predict(test, model_dir)
    sub.to_parquet("submission.parquet", index=False)
    assert pd.read_parquet("submission.parquet").equals(sub)
    print("AB01 ModernBERT raw rows", len(sub), flush=True)


if __name__ == "__main__":
    main()
