"""Stage-3 Pure-Text Exact 2^18 Distinct-Author Prompt DP (memory-safe sparse block clustering)."""
from functools import lru_cache
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csgraph
from scipy.spatial.distance import squareform
from scipy.special import log_softmax, softmax
from sklearn.preprocessing import normalize


@lru_cache(maxsize=4)
def _levels(n_classes: int):
    masks = np.arange(1 << n_classes, dtype=np.int32)
    bits = 1 << np.arange(n_classes, dtype=np.int32)
    size = np.zeros(len(masks), dtype=np.uint8)
    for bit in bits:
        size[bit : 2 * bit] = size[:bit] + 1
    levels = tuple(masks[size == k] for k in range(n_classes + 1))
    slot = np.empty_like(masks)
    for layer in levels:
        slot[layer] = np.arange(len(layer))
    return levels, bits, slot


@lru_cache(maxsize=36)
def _edges(n_classes: int, k: int):
    levels, bits, slot = _levels(n_classes)
    child = levels[k]
    used = (child[:, None] & bits) != 0
    labels = np.nonzero(used)[1].reshape(-1, k).astype(np.int32)
    parents = slot[child[:, None] ^ bits[labels]]
    return parents, labels


def distinct_marginals(unary: np.ndarray) -> np.ndarray:
    """Exact posterior over distinct authors (injective assignments) for 1 <= n <= 18 rows."""
    scores = np.asarray(unary, dtype=np.float64)
    n, classes = scores.shape
    if n == 1:
        return softmax(scores, axis=1)
    if not (1 <= n <= classes <= 18) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid unary shape/values: shape={scores.shape}")

    log_weight = np.zeros(1, dtype=np.float64)
    trace = []
    for row in range(n):
        parents, labels = _edges(classes, row + 1)
        incoming = log_weight[parents] + scores[row, labels]
        peak = incoming.max(axis=1)
        mass = np.exp(incoming - peak[:, None])
        total = mass.sum(axis=1)
        log_weight = peak + np.log(total)
        trace.append((parents, labels, mass / total[:, None]))

    posterior = np.exp(log_weight - log_weight.max())
    posterior /= posterior.sum()

    result = np.empty_like(scores)
    for row in range(n - 1, -1, -1):
        parents, labels, transition = trace.pop()
        flow = (posterior[:, None] * transition).ravel()
        result[row] = np.bincount(labels.ravel(), weights=flow, minlength=classes)
        posterior = np.bincount(parents.ravel(), weights=flow)
    return result


def build_sparse_cc_graph(x_unit: sparse.csr_matrix, tau_edge: float, block_size: int = 512) -> sparse.csr_matrix:
    """Block-wise sparse cosine similarity graph keeping only edges >= tau_edge (O(N) peak RAM)."""
    n = x_unit.shape[0]
    if n <= 1:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    x_t = x_unit.T.tocsc()
    rows, cols, vals = [], [], []
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = (x_unit[start:end] @ x_t).toarray().astype(np.float64)
        for li in range(end - start):
            gi = start + li
            row = block[li]
            row[gi] = 0.0
            cand = np.flatnonzero(row >= tau_edge)
            if cand.size > 0:
                rows.append(np.full(cand.size, gi, dtype=np.int32))
                cols.append(cand.astype(np.int32))
                vals.append(row[cand])
    if not rows:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    S = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float64,
    )
    S_mutual = S.minimum(S.T).tocsr()
    S_mutual.eliminate_zeros()
    return S_mutual


def extract_prompt_clusters_sparse(
    x_tfidf,
    tau_edge: float = 0.22,
    min_size: int = 2,
    max_size: int = 18,
    min_mean_sim: float = 0.20,
    max_dense_split: int = 160,
    block_size: int = 512,
):
    """Conservative average-linkage clustering on unit TF-IDF cosine similarity (memory-safe sparse)."""
    n = x_tfidf.shape[0]
    if n < min_size:
        return []
    x_unit = normalize(x_tfidf.astype(np.float32), norm="l2", copy=True).tocsr()
    S_mutual = build_sparse_cc_graph(x_unit, tau_edge=tau_edge, block_size=block_size)
    if S_mutual.nnz == 0:
        return []
    _, labels = csgraph.connected_components(S_mutual > 0, directed=False)

    clusters = []

    def dense_subsim(idx: np.ndarray) -> np.ndarray:
        sub = (x_unit[idx] @ x_unit[idx].T).toarray().astype(np.float64)
        np.fill_diagonal(sub, 0.0)
        return sub

    def check_add(idx: np.ndarray):
        sz = idx.size
        if not (min_size <= sz <= max_size):
            return
        sub = dense_subsim(idx)
        mean_s = float(sub.sum()) / (sz * (sz - 1))
        if mean_s >= min_mean_sim:
            clusters.append(idx)

    def split_avglink(idx: np.ndarray, tau: float):
        sz = idx.size
        if sz < min_size:
            return
        if sz <= max_size:
            check_add(idx)
            return
        if tau > 0.65:
            return
        sub = dense_subsim(idx)
        dist = np.clip(1.0 - sub, 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method="average")
        sub_lbl = fcluster(Z, t=1.0 - tau, criterion="distance")
        uniq = np.unique(sub_lbl)
        if uniq.size == 1:
            split_avglink(idx, tau + 0.04)
            return
        for u in uniq:
            part = idx[sub_lbl == u]
            if part.size <= max_size:
                check_add(part)
            else:
                split_avglink(part, tau + 0.04)

    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if idx.size < min_size:
            continue
        if idx.size <= max_size:
            check_add(idx)
        elif idx.size <= max_dense_split:
            split_avglink(idx, tau_edge + 0.04)
        else:
            t = tau_edge + 0.04
            stack = [idx]
            while stack and t <= 0.65:
                nxt = []
                for blk in stack:
                    sub_mat = S_mutual[blk][:, blk]
                    sub_adj = (sub_mat >= t).astype(np.int32)
                    _, sl = csgraph.connected_components(sub_adj, directed=False)
                    for u in np.unique(sl):
                        part = blk[sl == u]
                        if part.size < min_size:
                            continue
                        if part.size <= max_size:
                            check_add(part)
                        elif part.size <= max_dense_split:
                            split_avglink(part, t + 0.02)
                        else:
                            nxt.append(part)
                stack = nxt
                t += 0.04
    return clusters


def apply_prompt_dp_logprobs(
    lp_in: np.ndarray,
    clusters: list[np.ndarray],
    temp: float = 1.0,
    blend: float = 0.75,
    deadline_mono: float = 0.0,
):
    """Apply Exact 2^18 Prompt DP with log-linear soft blend on normalized log-probabilities."""
    lp_norm = log_softmax(np.asarray(lp_in, dtype=np.float64), axis=1)
    lp_out = lp_norm.copy()
    applied_clusters = 0
    applied_rows = 0
    stopped_early = False

    # Process smaller clusters first (near-instant) then larger clusters
    ordered = sorted(clusters, key=lambda arr: arr.size)
    for idx in ordered:
        if idx.size < 2 or idx.size > 18:
            continue
        if deadline_mono > 0.0 and (deadline_mono - time.monotonic()) < 90.0:
            stopped_early = True
            break
        dp_p = distinct_marginals(lp_norm[idx] / temp)
        dp_lp = np.log(np.clip(dp_p, 1e-12, 1.0))
        if blend >= 1.0 - 1e-9:
            lp_out[idx] = log_softmax(dp_lp, axis=1)
        else:
            lp_out[idx] = log_softmax((1.0 - blend) * lp_norm[idx] + blend * dp_lp, axis=1)
        applied_clusters += 1
        applied_rows += int(idx.size)

    return lp_out, {
        "total_clusters": len(clusters),
        "applied_clusters": applied_clusters,
        "applied_rows": applied_rows,
        "stopped_early": stopped_early,
    }


def run_self_test():
    """Fast commit-time self-test verifying 18-class DP math & sparse clustering."""
    rng = np.random.default_rng(123)
    # 1. Exact 18x18 doubly-stochastic check on synthetic scores
    u = rng.normal(0.0, 1.5, size=(18, 18))
    p = distinct_marginals(u)
    assert p.shape == (18, 18) and np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-7)
    assert np.allclose(p.sum(axis=0), 1.0, atol=1e-7)
    # 2. Incomplete prompt (n=6 < 18): rows sum to 1, columns <= 1
    p6 = distinct_marginals(u[:6])
    assert p6.shape == (6, 18) and np.allclose(p6.sum(axis=1), 1.0, atol=1e-7)
    assert (p6.sum(axis=0) <= 1.0 + 1e-7).all()
    # 3. Sparse clustering check on two distinct synthetic blocks
    x = np.zeros((10, 20), dtype=np.float32)
    x[:5, :10] = 1.0
    x[5:, 10:] = 1.0
    cl = extract_prompt_clusters_sparse(sparse.csr_matrix(x), tau_edge=0.22, min_mean_sim=0.20)
    assert sorted(len(c) for c in cl) == [5, 5], f"Unexpected self-test clusters: {cl}"
    print("PromptDP self-test OK (18x18 exact DP + n=6 partial DP + sparse avglink)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", required=True, help="Input NPZ with ids, labels, logits (log-probs)")
    ap.add_argument("--tfidf", required=True, help="Input sparse NPZ with test TF-IDF matrix")
    ap.add_argument("--out", required=True, help="Output submission parquet path")
    ap.add_argument("--report", default="", help="Optional JSON report path")
    ap.add_argument("--tau-edge", type=float, default=0.22)
    ap.add_argument("--min-mean-sim", type=float, default=0.20)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--blend", type=float, default=0.75)
    ap.add_argument("--deadline-mono", type=float, default=0.0)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    t0 = time.monotonic()
    if a.self_test:
        run_self_test()

    data = np.load(a.logits, allow_pickle=False)
    ids = data["ids"].astype(str)
    labels = [str(c) for c in data["labels"]]
    lp_in = data["logits"].astype(np.float64)
    x_tfidf = sparse.load_npz(a.tfidf)
    if x_tfidf.shape[0] != len(ids):
        raise ValueError(f"TF-IDF rows ({x_tfidf.shape[0]}) != logits rows ({len(ids)})")

    if len(ids) < 2 or len(labels) > 18:
        lp_out = log_softmax(lp_in, axis=1)
        stats = {"total_clusters": 0, "applied_clusters": 0, "applied_rows": 0, "stopped_early": False, "skipped": True}
    else:
        clusters = extract_prompt_clusters_sparse(
            x_tfidf,
            tau_edge=a.tau_edge,
            min_size=2,
            max_size=len(labels),
            min_mean_sim=a.min_mean_sim,
        )
        lp_out, stats = apply_prompt_dp_logprobs(
            lp_in,
            clusters,
            temp=a.temp,
            blend=a.blend,
            deadline_mono=a.deadline_mono,
        )
        stats["skipped"] = False

    if not np.isfinite(lp_out).all():
        raise ValueError("Non-finite PromptDP output log-probabilities")

    before = lp_in.argmax(axis=1)
    after = lp_out.argmax(axis=1)
    changed = int((before != after).sum())
    stats.update(
        {
            "n_rows": int(len(ids)),
            "changed_rows": changed,
            "changed_frac": round(changed / max(1, len(ids)), 5),
            "tau_edge": a.tau_edge,
            "min_mean_sim": a.min_mean_sim,
            "temp": a.temp,
            "blend": a.blend,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
    )

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": ids, "model": np.asarray(labels)[after]})
    sub.to_parquet(out_path, index=False)
    print(f"PromptDP stage complete: {json.dumps(stats)}", flush=True)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
