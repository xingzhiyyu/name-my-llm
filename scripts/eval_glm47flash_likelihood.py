"""Run in a Colab GPU session with train.csv in /content."""
import os
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("/content")
MODEL_REPO = "unsloth/GLM-4.7-Flash-GGUF"
MODEL_REV = "0d32489ecb9db6d2a4fc93bd27ef01519f95474d"
QUANTIZATION = os.environ.get("LIKELIHOOD_QUANTIZATION", "Q4_K_S")
MODEL_FILE = f"GLM-4.7-Flash-{QUANTIZATION}.gguf"
BINDING_REV = "c4efd1b38fdf97a6c6c132ae5fa8c80f6bfbd400"
LLM_MODELS = {"glm-5.3", "glm-5.3-flash"}
LIMIT = int(os.environ.get("LIKELIHOOD_PROMPTS", "12"))
MAX_TOKENS = 768
OUT = ROOT / f"glm47flash_likelihood_{QUANTIZATION.lower()}_{LIMIT}"
OUT.mkdir(exist_ok=True)


def summarize(scores):
    model_means = scores.groupby("model")["mean_logp"].agg(["size", "mean", "std"])
    model_means.sort_values("mean", ascending=False).to_csv(OUT / "by_model.csv")
    glm = scores["model"].isin(LLM_MODELS)
    centered = scores["mean_logp"] - scores.groupby("prompt_id")["mean_logp"].transform("mean")
    differences = scores.assign(glm=glm).groupby(["prompt_id", "glm"])["mean_logp"].mean().unstack()
    paired = differences[True] - differences[False]
    rng = np.random.default_rng(47)
    ci = np.quantile(rng.choice(paired, (5000, len(paired))).mean(axis=1), [0.025, 0.975])
    comparisons = scores.assign(glm=glm).groupby("prompt_id").apply(
        lambda group: roc_auc_score(group["glm"], group["mean_logp"]), include_groups=False
    )
    print(model_means.sort_values("mean", ascending=False).to_string())
    print(f"rows={len(scores)} prompts={len(paired)} glm_mean={scores.loc[glm, 'mean_logp'].mean():.5f} "
          f"other_mean={scores.loc[~glm, 'mean_logp'].mean():.5f} "
          f"paired_delta={paired.mean():.5f} paired_95_ci={ci.tolist()} "
          f"within_prompt_auroc={comparisons.mean():.5f} "
          f"centered_auroc={roc_auc_score(glm, centered):.5f} "
          f"raw_auroc={roc_auc_score(glm, scores['mean_logp']):.5f} "
          f"truncated={scores['truncated'].sum()}", flush=True)


def model_path():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REV, token=False)
    print(f"Ready: {MODEL_FILE}", flush=True)
    return path


def score_external(path, texts):
    scorer = os.environ["LIKELIHOOD_SCORER"]
    with TemporaryDirectory() as scratch, subprocess.Popen(
        [scorer, path, str(MAX_TOKENS)], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, text=True,
    ) as process:
        sample = Path(scratch) / "sample.txt"
        for text in texts:
            sample.write_text(text, encoding="utf-8")
            process.stdin.write(f"{sample}\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"Scorer stopped with exit status {process.wait()}")
            tokens, truncated, mean_logp = line.split()
            yield int(tokens), bool(int(truncated)), float(mean_logp)
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Scorer exited with status {process.returncode}")


def score_python(trained_model_path, texts):
    import torch
    from scipy.special import logsumexp

    assert torch.cuda.is_available(), "Use a Colab GPU runtime"
    print(torch.cuda.get_device_name(), flush=True)
    architecture = "".join(map(str, torch.cuda.get_device_capability()))
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet",
         f"git+https://github.com/abetlen/llama-cpp-python.git@{BINDING_REV}"],
        env={**os.environ, "CMAKE_ARGS": "-DGGML_CUDA=ON -DGGML_NATIVE=OFF "
             f"-DCMAKE_CUDA_ARCHITECTURES={architecture}",
             "CMAKE_BUILD_PARALLEL_LEVEL": "2"}, check=True,
    )
    from llama_cpp import Llama, llama_supports_gpu_offload

    assert llama_supports_gpu_offload()
    model = Llama(model_path=trained_model_path, n_ctx=MAX_TOKENS + 1, n_batch=256,
                  n_gpu_layers=-1, logits_all=True, verbose=True)
    for text in texts:
        tokens = model.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        used = np.asarray(tokens[:MAX_TOKENS + 1], dtype=int)
        assert len(used) > 1
        model.reset()
        model.eval(used[:-1].tolist())
        logits = model.scores[:len(used) - 1]
        target_logits = logits[np.arange(len(logits)), used[1:]]
        normalizers = np.concatenate([
            logsumexp(logits[start:start + 32], axis=1)
            for start in range(0, len(logits), 32)
        ])
        yield len(used) - 1, len(tokens) > len(used), float(np.mean(target_logits - normalizers))


def main():
    data = pd.read_csv(ROOT / "train.csv").dropna(subset=["text"])
    model_count = data["model"].nunique()
    eligible = data.groupby("prompt_id")["model"].nunique()
    prompt_ids = pd.Series(eligible[eligible == model_count].index)
    selected = prompt_ids.sample(n=min(LIMIT, len(prompt_ids)), random_state=47)
    data = data[data["prompt_id"].isin(selected)]
    assert not data.duplicated(["prompt_id", "model"]).any()

    score_path = OUT / "scores.csv"
    previous = pd.read_csv(score_path, dtype={"id": str}) if score_path.exists() else pd.DataFrame()
    completed = set(previous.get("id", []))
    pending = data[~data["id"].astype(str).isin(completed)].sort_values("prompt_id")
    if not pending.empty:
        score_responses = score_external if "LIKELIHOOD_SCORER" in os.environ else score_python
        response_scores = score_responses(model_path(), pending["text"])
        for prompt_id, group in pending.groupby("prompt_id", sort=False):
            rows = []
            for row in group.itertuples(index=False):
                tokens, truncated, mean_logp = next(response_scores)
                assert np.isfinite(mean_logp), row.id
                rows.append(dict(id=row.id, prompt_id=prompt_id, model=row.model,
                                 tokens=tokens, truncated=truncated, mean_logp=mean_logp))
            pd.DataFrame(rows).to_csv(score_path, mode="a", header=not score_path.exists(), index=False)
            print(f"Scored prompt {prompt_id}: {len(rows)} responses", flush=True)
        if next(response_scores, None) is not None:
            raise RuntimeError("Received more scores than inputs")
    scores = pd.read_csv(score_path)
    assert len(scores) == len(data), (len(scores), len(data))
    summarize(scores)


if __name__ == "__main__":
    main()
