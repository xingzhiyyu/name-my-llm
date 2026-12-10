"""Prompt-grouped GLM transfer experiment. Run from the experiment directory."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from punctuation_features import PunctuationFeatures

MODELS = ["glm-5.3", "glm-5.3-flash"]
DOMAINS = ["official", "older", "latest", "pool"]
TOKEN = re.compile(r"[^\W\d_]+|\d+|[^\w\s]", re.UNICODE)
DASHES = str.maketrans("‘’“”–—", "''\"\"--")


def normalized(text):
    text = unicodedata.normalize("NFKC", text).translate(DASHES)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|[-*+]|\d+[.)])\s+", "", text)
    return re.sub(r"\s+", " ", text.replace("**", "").replace("```", "")).strip()


def masked(text):
    return " ".join(
        token if token in ENGLISH_STOP_WORDS or not token.isalnum() else "WORD"
        for token in TOKEN.findall(normalized(text).lower())
    )


def masked_prefix(text):
    words = re.findall(r"[^\W\d_]+", normalized(text).lower())[:80]
    return " ".join(word if word in ENGLISH_STOP_WORDS else "WORD" for word in words)


def key(text):
    return " ".join(re.findall(r"\w+", normalized(text).lower()))


def load_data(root, pool_limit):
    inputs = [
        pd.read_csv(root.parent / "train.csv"),
        pd.read_csv(root / "glm/glm_all_prompts.csv").rename(columns={"response": "text"}),
        pd.read_csv(root / "glm/batches/glm_prompts_520_919.csv").rename(columns={"response": "text"}),
        pd.read_parquet(root.parent / "data/ntl_open_pool.parquet",
                        columns=["text", "model", "prompt_canon"]).rename(
                            columns={"prompt_canon": "prompt_id"}),
    ]
    seen = set()
    frames = []
    audit = {}
    for domain, data in zip(DOMAINS, inputs):
        data = data[data.model.isin(MODELS)].dropna(subset=["text", "prompt_id"]).copy()
        data["label"] = (data.model == MODELS[1]).astype(int)
        data["key"] = data.text.map(key)
        initial = len(data)
        blocked = data.loc[data.key.isin(seen), "prompt_id"]
        data = data[~data.prompt_id.isin(blocked)]
        # If the same normalized answer occurs under different prompts or labels,
        # remove all affected prompts. Pool repeats within one cell are harmless.
        duplicates = data[["key", "prompt_id", "label"]].drop_duplicates()
        ambiguous = duplicates.loc[duplicates.key.duplicated(keep=False), "prompt_id"]
        data = data[~data.prompt_id.isin(ambiguous)]
        data = data.sample(frac=1, random_state=52).drop_duplicates(["prompt_id", "label"])
        paired = data.groupby("prompt_id").label.transform("size") == 2
        data = data[paired].copy()
        if domain == "pool" and pool_limit < data.prompt_id.nunique():
            selected = np.random.default_rng(52).choice(
                data.prompt_id.unique(), pool_limit, replace=False)
            data = data[data.prompt_id.isin(selected)].copy()
        seen.update(data.key)
        audit[domain] = {"initial_rows": initial, "cross_source_blocked_prompts": blocked.nunique(),
                         "ambiguous_prompts": ambiguous.nunique(), "pairs": len(data) // 2}
        data["domain"] = domain
        frames.append(data.sort_values(["prompt_id", "label"]))
    frame = pd.concat(frames, ignore_index=True)
    assert (frame.label.to_numpy().reshape(-1, 2) == [0, 1]).all()
    return frame, audit


def style_features(texts):
    rows = []
    for text in texts:
        words = re.findall(r"[^\W\d_]+", text.lower())
        lines = re.split(r"[.!?]+(?:\s+|$)", text)
        lens = np.array([len(line.split()) for line in lines if line.strip()] or [0])
        n = max(len(words), 1)
        rows.append([
            np.log1p(n), len(set(words)) / n, sum(map(len, words)) / n,
            np.log1p(len(lens)), lens.mean(), lens.std(), lens[0], lens[-1],
            *(text.count(p) / n for p in ",.!?()/-"),
            sum(word in ENGLISH_STOP_WORDS for word in words) / n,
            len(re.findall(r"\d+", text)) / n,
            int(bool(re.search(r"(?m)^\s*(?:#|[-*+]\s)|\*\*", text))),
        ])
    return np.column_stack([rows, PunctuationFeatures().transform(texts)])


class TextFeatures:
    """Tokenize once, then fit the vocabulary filter and IDF on each fold."""

    def __init__(self, texts, kind):
        if kind in {"masked", "masked_prefix"}:
            specs = [{"analyzer": "word", "token_pattern": r"\S+", "ngram_range": (1, 3)}]
        else:
            specs = [{"analyzer": "char_wb", "ngram_range": (2, 5)},
                     {"analyzer": "word", "ngram_range": (1, 2)}]
        self.counts = [
            CountVectorizer(dtype=np.float32, **spec).fit_transform(texts)
            for spec in specs
        ]

    def fit_on(self, train, evaluate=None):
        matrices = []
        for counts in self.counts:
            fit_counts = counts[train]
            selected = np.flatnonzero(np.bincount(
                fit_counts.indices, minlength=fit_counts.shape[1]) >= 3)
            if len(selected) > 24000:
                frequency = np.asarray(fit_counts[:, selected].sum(axis=0)).ravel()
                selected = np.sort(selected[np.argsort(-frequency)[:24000]])
            transformer = TfidfTransformer(sublinear_tf=True).fit(fit_counts[:, selected])
            if evaluate is None:
                matrix = counts[:, selected]
            else:
                matrix = counts[evaluate][:, selected]
            matrices.append(transformer.transform(matrix))
        return sparse.hstack(matrices, format="csr")


def classifier():
    return LogisticRegression(C=1.0, solver="liblinear", max_iter=1000)


def fit_predict(x, train, test, y, weights=None, pair=False):
    if pair:
        matrix = x[train[1::2]] - x[train[::2]]
        both = sparse.vstack([matrix, -matrix]) if sparse.issparse(x) else np.vstack([matrix, -matrix])
        labels = np.repeat([1, 0], matrix.shape[0])
        w = None if weights is None else np.tile(weights[1::2], 2)
        model = classifier().fit(both, labels, sample_weight=w)
        score = model.decision_function(x[test])
        # Calibrate at the target training midpoint outside the fold under test.
        return score
    return classifier().fit(x[train], y[train], sample_weight=weights).decision_function(x[test])


def source_weights(x, source, target):
    idx = np.r_[source, target]
    label = np.repeat([0, 1], [len(source), len(target)])
    probe = LogisticRegression(C=1, class_weight="balanced", solver="liblinear")
    probe.fit(x[idx], label)
    log_odds = probe.decision_function(x[source]).reshape(-1, 2).mean(axis=1)
    odds = np.exp(np.clip(log_odds, -2.3, 2.3))
    return np.repeat(odds / odds.mean(), 2)


def gpu_alignment(x, groups, held_out, target, mode, device):
    """Align the first two moments using only each domain's training rows."""
    anchor = torch.as_tensor(x[target], device=device, dtype=torch.float64)
    center = anchor.mean(0)

    def covariance(block):
        centered = block - block.mean(0)
        cov = centered.T @ centered / (len(block) - 1)
        diagonal = torch.eye(cov.shape[0], dtype=cov.dtype, device=device)
        return 0.8 * cov + 0.2 * diagonal

    def power(matrix, exponent):
        values, vectors = torch.linalg.eigh(matrix)
        return (vectors * values.clamp_min(1e-5).pow(exponent)) @ vectors.T

    target_root = power(covariance(anchor), 0.5) if mode == "coral" else None
    aligned = x.copy()
    for domain, index in groups.items():
        if domain == "official":
            continue
        block = torch.as_tensor(x[index], device=device, dtype=torch.float64)
        src_center = block.mean(0)
        apply_idx = np.r_[index, held_out[domain]]
        centered = torch.as_tensor(x[apply_idx], device=device, dtype=torch.float64) - src_center
        if mode == "coral":
            centered = centered @ power(covariance(block), -0.5) @ target_root
        aligned[apply_idx] = (centered + center).cpu().numpy()
    return aligned


def diagnostics(x, train, tests, domain, fold, kind):
    rows = []
    official_train = train["official"]
    official_test = tests["official"]
    for source in ["latest", "older", "pool"]:
        idx = np.r_[official_train, train[source]]
        test_idx = np.r_[official_test, tests[source]]
        label = (domain == source).astype(int)
        probe = LogisticRegression(C=1, class_weight="balanced", solver="liblinear")
        model = probe.fit(x[idx], label[idx])
        rows.extend((fold, kind, source, int(i), int(label[i]), float(score))
                    for i, score in zip(test_idx, model.decision_function(x[test_idx])))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-limit", type=int, default=4000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path.cwd()
    frame, audit = load_data(root, args.pool_limit)
    print(json.dumps(audit), flush=True)
    texts = frame.text.to_numpy()
    domain = frame.domain.to_numpy()
    y = frame.label.to_numpy()
    indexes = {d: np.flatnonzero(domain == d).reshape(-1, 2) for d in DOMAINS}
    splits = {
        d: list(KFold(n_splits=5, shuffle=True, random_state=52).split(idx))
        for d, idx in indexes.items()
    }
    normalized_texts = np.array([normalized(t) for t in texts])
    masked_texts = np.array([masked(t) for t in texts])
    prefix_texts = np.array([masked_prefix(t) for t in texts])
    style = style_features(texts)
    count_features = {kind: TextFeatures(values, kind) for kind, values in [
        ("raw", texts), ("normalized", normalized_texts), ("masked", masked_texts),
        ("masked_prefix", prefix_texts),
    ]}
    predictions = []
    probes = []

    for fold in range(5):
        train = {d: idx[splits[d][fold][0]].ravel() for d, idx in indexes.items()}
        test = {d: idx[splits[d][fold][1]].ravel() for d, idx in indexes.items()}
        target = train["official"]
        source = np.r_[train["older"], train["latest"]]
        # Fixed 50% target loss for mixed arms, with the two synthetic batches
        # receiving equal shares of the external loss.
        joint = np.r_[target, source]
        weight = np.r_[np.ones(len(target)),
                       np.full(len(train["older"]), len(target) / (2 * len(train["older"]))),
                       np.full(len(train["latest"]), len(target) / (2 * len(train["latest"])))]
        evaluate = np.concatenate(list(test.values()))

        def run(kind, arm, x, fit, weights=None, pair=False):
            eval_index = np.r_[target, evaluate] if pair else evaluate
            scores = fit_predict(x, fit, eval_index, y, weights, pair)
            if pair:
                scores = scores[len(target):] - scores[:len(target)].mean()
            predictions.extend((fold, kind, arm, int(i), float(s))
                               for i, s in zip(evaluate, scores))

        for kind, feature_texts in [("raw", texts), ("normalized", normalized_texts),
                                    ("masked", masked_texts), ("masked_prefix", prefix_texts),
                                    ("style", None), ("length", None)]:
            if feature_texts is None:
                dense = style[:, :1] if kind == "length" else style
                x = StandardScaler().fit(dense[target]).transform(dense).clip(-8, 8)
            else:
                x = count_features[kind].fit_on(np.r_[joint, train["pool"]])
            probes.extend(diagnostics(x, train, test, domain, fold, kind))
            for d in DOMAINS:
                run(kind, d, x, train[d])
            run(kind, "synthetic", x, source)
            latest = train["latest"]
            run(kind, "official_plus_latest_balanced", x, np.r_[target, latest],
                np.r_[np.ones(len(target)), np.full(len(latest), len(target)/len(latest))])
            run(kind, "official_plus_synthetic_unweighted", x, joint)
            run(kind, "official_plus_synthetic_balanced", x, joint, weight)
            run(kind, "official_plus_pool_balanced", x, np.r_[target, train["pool"]],
                np.r_[np.ones(len(target)), np.full(len(train["pool"]), len(target)/len(train["pool"]))])
            balanced_odds = np.concatenate([source_weights(x, train[d], target)
                                           for d in ["older", "latest"]])
            run(kind, "official_plus_synthetic_reweighted", x, joint,
                weight * np.r_[np.ones(len(target)), balanced_odds])
            run(kind, "official_pair", x, target, pair=True)
            run(kind, "synthetic_pair", x, source, pair=True)
            run(kind, "official_plus_synthetic_pair", x, joint, weight, pair=True)
            for mode in ["mean", "coral"] if kind == "style" else []:
                aligned = gpu_alignment(x, train, test, target, mode, args.device)
                run(kind, f"official_plus_synthetic_{mode}", aligned, joint, weight)
                run(kind, f"official_plus_synthetic_{mode}_pair", aligned, joint, weight, True)
            print(f"completed fold {fold + 1}/5 representation {kind}", flush=True)

    results = pd.DataFrame(predictions, columns=["fold", "feature", "arm", "row", "score"])
    metadata = frame[["prompt_id", "domain", "label"]]
    results.join(metadata, on="row").to_csv("predictions.csv.gz", index=False)
    pd.DataFrame(probes, columns=["fold", "feature", "source", "row", "label", "score"]
                 ).to_csv("domain_predictions.csv.gz", index=False)
    frame["words"] = [len(t.split()) for t in texts]
    frame["markdown"] = [bool(re.search(r"(?m)^\s*(?:#|[-*+]\s)|\*\*", t)) for t in texts]
    frame["newline"] = ["\n" in t for t in texts]
    frame["dash"] = ["—" in t for t in texts]
    frame["colon"] = [":" in t for t in texts]
    frame["semicolon"] = [";" in t for t in texts]
    summary = frame.groupby(["domain", "label"])[["words", "markdown", "newline", "dash", "colon", "semicolon"]].mean()
    summary.to_csv("profile.csv")
    frame[["domain", "prompt_id", "label", "words"]].to_csv("lengths.csv", index=False)
    Path("audit.json").write_text(json.dumps(audit, indent=2))
    print("experiment complete", flush=True)


if __name__ == "__main__":
    main()
