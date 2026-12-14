"""Score a stratified response sample with Qwen3.8-27B token log-likelihood.

Run from this repository with ``colab exec -s <session> -f scripts/eval_qwen38_likelihood.py``.
The expected remote data file is ``/content/train.csv``.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

ROOT = Path("/content")
MODEL_ID = "Qwen/Qwen3.8-27B"
LIMIT = int(os.environ.get("LIKELIHOOD_PROMPTS", "12"))
MAX_TOKENS = int(os.environ.get("LIKELIHOOD_MAX_TOKENS", "768"))
OUT = ROOT / f"qwen38_27b_likelihood_{LIMIT}"
OUT.mkdir(exist_ok=True)
LLM_MODELS = {"glm-5.3", "glm-5.3-flash"}


def summarize(scores):
    means = scores.groupby("model")["mean_logp"].agg(["size", "mean", "std"])
    means.sort_values("mean", ascending=False).to_csv(OUT / "by_model.csv")
    is_glm = scores["model"].isin(LLM_MODELS)
    centered = scores["mean_logp"] - scores.groupby("prompt_id")["mean_logp"].transform("mean")
    paired = scores.assign(glm=is_glm).groupby(["prompt_id", "glm"])["mean_logp"].mean().unstack()
    delta = paired[True] - paired[False]
    rng = np.random.default_rng(47)
    ci = np.quantile(rng.choice(delta, (5000, len(delta))).mean(axis=1), [0.025, 0.975])
    within = scores.assign(glm=is_glm).groupby("prompt_id").apply(
        lambda group: roc_auc_score(group["glm"], group["mean_logp"]), include_groups=False
    )
    print(means.sort_values("mean", ascending=False).to_string())
    print(f"rows={len(scores)} prompts={len(delta)} glm_mean={scores.loc[is_glm, 'mean_logp'].mean():.5f} "
          f"other_mean={scores.loc[~is_glm, 'mean_logp'].mean():.5f} "
          f"paired_delta={delta.mean():.5f} paired_95_ci={ci.tolist()} "
          f"within_prompt_auroc={within.mean():.5f} "
          f"centered_auroc={roc_auc_score(is_glm, centered):.5f} "
          f"raw_auroc={roc_auc_score(is_glm, scores['mean_logp']):.5f} "
          f"truncated={scores['truncated'].sum()}", flush=True)


def load_model():
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade",
                    "transformers", "accelerate", "bitsandbytes"], check=True)
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available in this Colab runtime")
    print(f"GPU: {torch.cuda.get_device_name(0)}; VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB", flush=True)
    # 4-bit NF4 keeps the 27B model within an A100 40GB runtime while retaining
    # substantially more scoring fidelity than a small GGUF quantization.
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, device_map="auto", quantization_config=quant,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Loaded {MODEL_ID} in 4-bit NF4", flush=True)
    return torch, tokenizer, model


def score_text(torch, tokenizer, model, text):
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    ids = encoded["input_ids"][0]
    used = ids[:MAX_TOKENS + 1]
    if len(used) < 2:
        raise ValueError("Response has fewer than two tokens")
    # The model is text-scoring only; move inputs to the first model device.
    device = model.get_input_embeddings().weight.device
    input_ids = used.unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[0, :-1].float().cpu().numpy()
    targets = used[1:].numpy()
    selected = logits[np.arange(len(targets)), targets]
    return len(targets), len(ids) > len(used), float(np.mean(selected - logsumexp(logits, axis=1)))


def main():
    data = pd.read_csv(ROOT / "train.csv").dropna(subset=["text"])
    model_count = data["model"].nunique()
    complete = data.groupby("prompt_id")["model"].nunique()
    prompt_ids = pd.Series(complete[complete == model_count].index)
    selected = prompt_ids.sample(n=min(LIMIT, len(prompt_ids)), random_state=47)
    data = data[data["prompt_id"].isin(selected)].sort_values(["prompt_id", "model"])
    assert not data.duplicated(["prompt_id", "model"]).any()

    score_path = OUT / "scores.csv"
    old = pd.read_csv(score_path, dtype={"id": str}) if score_path.exists() else pd.DataFrame()
    completed = set(old.get("id", []))
    pending = data[~data["id"].astype(str).isin(completed)]
    if not pending.empty:
        import torch
        torch, tokenizer, model = load_model()
        rows = []
        scored = 0
        for row in pending.itertuples(index=False):
            tokens, truncated, mean_logp = score_text(torch, tokenizer, model, row.text)
            pd.DataFrame([dict(id=row.id, prompt_id=row.prompt_id, model=row.model,
                               tokens=tokens, truncated=truncated, mean_logp=mean_logp)]).to_csv(
                score_path, mode="a", header=not score_path.exists(), index=False
            )
            scored += 1
            if scored % 12 == 0:
                print(f"Scored {scored}/{len(pending)} responses", flush=True)
        if scored % 12:
            print(f"Scored {scored}/{len(pending)} responses", flush=True)
        del model
        torch.cuda.empty_cache()
    scores = pd.read_csv(score_path)
    assert len(scores) == len(data), (len(scores), len(data))
    summarize(scores)
    print(f"Saved results: {OUT}", flush=True)


if __name__ == "__main__":
    main()
