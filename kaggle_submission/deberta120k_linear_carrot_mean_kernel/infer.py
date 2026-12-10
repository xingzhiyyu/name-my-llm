"""Kaggle inference script for Name That LLM:
Temp-calibrated PoE + Unsupervised Sinkhorn blend of:
  1) TF-IDF + K-Means centering (alpha=1.0) Linear 120k
  2) DeBERTa-v3-base fine-tuned on 120k Open Pool + official train
"""
import gc
import json
import os
import subprocess
import sys
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path


def install_offline_runtime():
    wheels = sorted(Path("/kaggle/input").rglob("bitsandbytes-0.49.2-*.whl"))
    if wheels:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                        str(wheels[0])], check=True)


if __name__ == "__main__":
    install_offline_runtime()

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig,
    Qwen3ForSequenceClassification,
)
from transformers.modeling_outputs import SequenceClassifierOutputWithPast
from peft import PeftModel, prepare_model_for_kbit_training

T_LIN = 0.4275
T_DEB = 1.2099
W_DEB = 0.60
SINKHORN_ITERS = 30
SINKHORN_MIN_ROWS = 100
DEBERTA_MAX_LEN = 512
DEBERTA_BATCH_SIZE = 24


def find_input_file(filename: str, env_dir_key: str | None = None) -> Path:
    if env_dir_key and os.environ.get(env_dir_key):
        p = Path(os.environ[env_dir_key])
        if p.is_file():
            return p
        cand = p / filename
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Expected {filename} under {p}")

    root = Path("/kaggle/input")
    direct_candidates = [
        root / "name-that-llm" / filename,
        root / "competitions" / "name-that-llm" / filename,
        root / "name-that-llm-open-pool-120k-weights" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-open-pool-120k-weights" / filename,
        root / "name-that-llm-deberta-pool120k-weights" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-deberta-pool120k-weights" / filename,
    ]
    for path in direct_candidates:
        if path.exists():
            return path
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sinkhorn(probs: np.ndarray, n_iter: int = SINKHORN_ITERS) -> np.ndarray:
    q = np.clip(probs.astype(np.float64), 1e-12, None)
    num_classes = q.shape[1]
    for _ in range(n_iter):
        q /= q.mean(axis=0, keepdims=True) * num_classes
        q /= q.sum(axis=1, keepdims=True)
    return q


def build_tfidf(texts, char_vocab, word_vocab, char_idf, word_idf):
    char_cv = CountVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        lowercase=True,
        vocabulary=char_vocab,
        dtype=np.float32,
    )
    word_cv = CountVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        vocabulary=word_vocab,
        dtype=np.float32,
    )

    def _transform(cv, idf):
        mat = cv.transform(texts).astype(np.float32)
        if mat.nnz > 0:
            mat.data = 1.0 + np.log(mat.data)
        mat = mat @ sparse.diags(idf, format="csr")
        return normalize(mat, norm="l2", copy=False)

    return sparse.hstack([_transform(char_cv, char_idf), _transform(word_cv, word_idf)], format="csr")


def predict_linear_logits(x, coef, intercept, alpha):
    raw_scores = x @ coef.T
    if x.shape[0] <= 30:
        return raw_scores + intercept

    norm = np.asarray(x.multiply(x).sum(axis=1)).ravel()
    rows = np.arange(x.shape[0])
    best_inertia = float("inf")
    correction = None
    for seed in (42, 43, 44):
        rng = np.random.default_rng(seed)
        centers = x[rng.choice(len(rows), 30, replace=False)].toarray()
        previous = None
        for _ in range(60):
            distances = norm[:, None] + (centers ** 2).sum(1) - 2 * (x @ centers.T)
            labels = distances.argmin(axis=1)
            if np.array_equal(labels, previous):
                break
            previous = labels
            membership = sparse.csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (labels, rows)), shape=(30, len(rows))
            )
            counts = np.bincount(labels, minlength=30)
            used = counts > 0
            centers[used] = (membership @ x).toarray()[used] / counts[used, None]
        distances = norm[:, None] + (centers ** 2).sum(1) - 2 * (x @ centers.T)
        labels = distances.argmin(axis=1)
        inertia = distances[rows, labels].sum()
        if inertia < best_inertia:
            best_inertia = inertia
            correction = (centers @ coef.T)[labels]
    return raw_scores - alpha * correction + intercept


def predict_deberta_logits(texts, model_dir: Path, target_classes: list[str]) -> np.ndarray:
    force_cpu = os.environ.get("FORCE_CPU", "0") == "1"
    device = torch.device(
        "cpu" if force_cpu
        else ("cuda" if torch.cuda.is_available()
              else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    batch_size = DEBERTA_BATCH_SIZE if device.type != "cpu" else 8
    print(f"Loading DeBERTa 120k from {model_dir} on {device} (dtype={dtype}, bs={batch_size})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, torch_dtype=dtype, local_files_only=True
    )
    model.to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    deb_classes = [id2label[i] for i in range(len(id2label))]
    assert set(deb_classes) == set(target_classes), (
        f"Class set mismatch: {set(deb_classes)} vs {set(target_classes)}"
    )
    col_perm = [deb_classes.index(c) for c in target_classes]

    order = np.argsort([len(t) for t in texts], kind="stable")
    n = len(texts)
    logits = np.zeros((n, len(target_classes)), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            batch_texts = [texts[i] for i in idx]
            enc = tokenizer(
                batch_texts,
                padding=True,
                pad_to_multiple_of=8,
                truncation=True,
                max_length=DEBERTA_MAX_LEN,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).logits.float().cpu().numpy()
            logits[idx] = out[:, col_perm]
            if (start // batch_size) % 25 == 0 and start > 0:
                print(f"DeBERTa progress: {min(start + batch_size, n)}/{n}", flush=True)

    return logits


def predict_blend(texts, vocab_path: Path, npz_path: Path, deberta_dir: Path):
    """Return aligned class names and the existing blend's probabilities."""
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as weights:
        classes = [str(c) for c in weights["classes"]]

    # Run DeBERTa first and free memory before TF-IDF/BLAS operations
    z_deb = predict_deberta_logits(texts, deberta_dir, classes)
    gc.collect()
    print(f"DeBERTa 120k logits computed: shape={z_deb.shape}, std={z_deb.std():.3f}", flush=True)

    with np.load(npz_path) as weights:
        x = build_tfidf(
            texts,
            vocab["char_vocab"],
            vocab["word_vocab"],
            weights["char_idf"],
            weights["word_idf"],
        )
        z_lin = predict_linear_logits(x, weights["coef"], weights["intercept"], vocab["alpha"])
    print(f"Linear logits computed: shape={z_lin.shape}, std={z_lin.std():.3f}", flush=True)

    p_lin = softmax(z_lin / T_LIN)
    p_deb = softmax(z_deb / T_DEB)
    log_poe = W_DEB * np.log(np.clip(p_deb, 1e-12, 1.0)) + (1.0 - W_DEB) * np.log(np.clip(p_lin, 1e-12, 1.0))
    p_blend = softmax(log_poe)

    if len(texts) >= SINKHORN_MIN_ROWS:
        p_final = sinkhorn(p_blend, n_iter=SINKHORN_ITERS)
        print(f"Applied unsupervised Sinkhorn ({SINKHORN_ITERS} iters) on {len(texts)} rows", flush=True)
    else:
        p_final = p_blend
        print(f"Skipped Sinkhorn because n={len(texts)} < {SINKHORN_MIN_ROWS}", flush=True)

    return classes, p_final



def encode(texts, tokenizer):
    features = []
    truncated = 0
    for start in range(0, len(texts), 128):
        batch = tokenizer(texts[start:start + 128], add_special_tokens=False,
                          truncation=False, return_attention_mask=False)["input_ids"]
        for ids in batch:
            if not ids:
                ids = [tokenizer.eos_token_id]
            if len(ids) > 1024:
                ids = ids[:768] + ids[-256:]
                truncated += 1
            features.append({"input_ids": ids})
    print(f"Tokenized {len(features)} rows, truncated {truncated}", flush=True)
    return features

def collate(examples, tokenizer):
    features = [{"input_ids": example["input_ids"]} for example in examples]
    result = tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    if "labels" in examples[0]:
        result["labels"] = torch.tensor([example["labels"] for example in examples], dtype=torch.long)
    return result

@torch.inference_mode()
def batch_logits(model, batch, dtype):
    with torch.autocast("cuda", dtype=dtype):
        return model(**{name: tensor.to("cuda") for name, tensor in batch.items()}).logits.float().cpu()

def predict(model, features, tokenizer, batch_size, dtype):
    model.eval()
    lengths = np.array([len(example["input_ids"]) for example in features])
    order = np.argsort(lengths, kind="stable")
    logits = np.empty((len(features), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        batch = collate([features[i] for i in rows], tokenizer)
        logits[rows] = batch_logits(model, batch, dtype).detach().numpy()
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite inference logits")
    return logits

def blend(base, qwen_logits, weight, temperature, threshold, kimi_index=None, kimi_weight=0.0):
    """Add Qwen evidence in log probability space on ambiguous base predictions."""
    margin = np.diff(np.sort(base, axis=1)[:, -2:], axis=1)
    applied = weight * (margin < threshold)
    p = softmax((1 - applied) * np.log(np.clip(base, 1e-12, 1))
                + applied * qwen_logits / temperature)
    if not kimi_weight:
        return p
    qwen = softmax(qwen_logits / temperature)
    scores = np.log(np.clip(p, 1e-12, 1))
    scores[:, kimi_index] += kimi_weight * (
        np.log(np.clip(qwen[:, kimi_index], 1e-12, 1)) - scores[:, kimi_index]
    )
    return softmax(scores)


def qwen_base_path():
    if override := os.environ.get("LOCAL_QWEN_DIR"):
        return Path(override)
    for index in Path("/kaggle/input").rglob("model.safetensors.index.json"):
        config_file = index.parent / "config.json"
        if config_file.is_file():
            config = json.loads(config_file.read_text())
            if (config.get("model_type") == "qwen3" and config.get("hidden_size") == 4096
                    and config.get("num_hidden_layers") == 36 and not config.get("quantization_config")):
                return index.parent
    raise FileNotFoundError("Unquantized Qwen3-8B Kaggle model source")


class Qwen3ForMeanSequenceClassification(Qwen3ForSequenceClassification):
    use_mean_pooling = True
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None, **kwargs,
    ):
        if not self.use_mean_pooling:
            return super().forward(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                labels=labels, use_cache=use_cache, **kwargs,
            )
        if attention_mask is None or attention_mask.ndim != 2:
            raise ValueError("Mean pooling requires a two-dimensional token attention mask")
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=use_cache, **kwargs,
        )
        mask = attention_mask.unsqueeze(-1).to(dtype=torch.bool)
        hidden = outputs.last_hidden_state
        summed = hidden.masked_fill(~mask, 0).sum(dim=1, dtype=torch.float32)
        count = mask.sum(dim=1).clamp_min(1)
        logits = self.score((summed / count).to(dtype=hidden.dtype))
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits.float(), labels)
        return SequenceClassifierOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )



def carrot_mean_logits(texts, classes, adapter_folder, share):
    from tempfile import TemporaryDirectory
    metadata = json.loads((adapter_folder / "pooling.json").read_text())
    if metadata.get("pooling") != "mean":
        raise ValueError("The Carrot classifier requires a mean-pooling adapter")
    model_dir = qwen_base_path()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = Qwen3ForMeanSequenceClassification.from_pretrained(
        model_dir, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id={label: idx for idx, label in enumerate(classes)},
        use_cache=False, pad_token_id=tokenizer.pad_token_id, dtype=dtype,
        attn_implementation="sdpa", local_files_only=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        ),
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(model, adapter_folder, adapter_name="carrot")
    print(f"Loaded Carrot mean adapter from {adapter_folder}", flush=True)
    features = encode(texts, tokenizer)
    carrot = predict(model, features, tokenizer, batch_size=8, dtype=dtype)
    if share == 1.0:
        return carrot
    previous = find_input_file("fold_0.adapter_config.json", env_dir_key="LOCAL_PREVIOUS_ADAPTERS").parent
    model.get_base_model().use_mean_pooling = False
    total = np.zeros_like(carrot, dtype=np.float64)
    with TemporaryDirectory() as directory:
        for fold in range(5):
            name = f"fold_{fold}"
            path = Path(directory) / name
            path.mkdir()
            for filename in ("adapter_config.json", "adapter_model.safetensors"):
                (path / filename).symlink_to((previous / f"{name}.{filename}").resolve(strict=True))
            model.load_adapter(path, adapter_name=name, is_trainable=False)
            model.set_adapter(name)
            total += predict(model, features, tokenizer, batch_size=8, dtype=dtype)
            model.set_adapter("carrot")
            model.delete_adapter(name)
    return (1 - share) * total / 5 + share * carrot


def main():
    test_path = find_input_file("test.csv", env_dir_key="LOCAL_TEST_CSV")
    vocab_path = find_input_file("vocab.json", env_dir_key="LOCAL_LINEAR_DIR")
    weights_path = find_input_file("portable_model.npz", env_dir_key="LOCAL_LINEAR_DIR")
    deberta_dir = find_input_file("model.safetensors", env_dir_key="LOCAL_DEBERTA_DIR").parent
    adapter_dir = find_input_file("pooling.json", env_dir_key="LOCAL_QWEN_ADAPTERS").parent
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False, na_filter=False)
    if test.empty or not test.id.is_unique:
        raise ValueError("Expected nonempty test data with unique IDs")
    texts = test.text.tolist()
    classes, base = predict_blend(texts, vocab_path, weights_path, deberta_dir)
    gc.collect()
    torch.cuda.empty_cache()

    qwen_classes = sorted(classes)
    policy = json.loads((adapter_dir / "fusion.json").read_text())
    share = policy.pop("carrot_share", 1.0)
    rebalance = policy.pop("rebalance", False)
    qwen = carrot_mean_logits(texts, qwen_classes, adapter_dir, share)
    qwen = qwen[:, [qwen_classes.index(c) for c in classes]]
    policy["kimi_index"] = classes.index("kimi-k3")
    p = blend(base, qwen, **policy)
    if rebalance and len(texts) >= SINKHORN_MIN_ROWS:
        p = sinkhorn(p, n_iter=SINKHORN_ITERS)
    output = Path(os.environ.get("LOCAL_OUTPUT_PARQUET", "/kaggle/working/submission.parquet"))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test.id, "model": np.asarray(classes)[p.argmax(axis=1)]}).to_parquet(output, index=False)
    print(f"Wrote {len(test)} predictions to {output}", flush=True)


if __name__ == "__main__":
    main()
