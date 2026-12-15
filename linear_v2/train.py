"""One pass over 200k shuffled rows with official supervision at each step."""

from pathlib import Path
import os, time, json
import numpy as np
from scipy import sparse
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F

os.chdir(Path(__file__).resolve().parent)


def cuda(x):
    x = x.tocsr()
    return torch.sparse_csr_tensor(
        torch.as_tensor(x.indptr, device="cuda"),
        torch.as_tensor(x.indices, device="cuda"),
        torch.as_tensor(x.data, device="cuda"),
        size=x.shape,
        device="cuda",
    )


def metrics(y, z):
    pred = z.argmax(1)
    return dict(
        correct=int((y == pred).sum()),
        accuracy=float((y == pred).mean()),
        macro_f1=float(f1_score(y, pred, average="macro")),
    )


def fit():
    t = time.time()
    torch.manual_seed(42)
    f = np.load("targets.npz")
    labels = f["labels"]
    yp = f["pool"]
    x = sparse.load_npz("tr.npz")
    adj = sparse.load_npz("tr_neighbors.npz")
    assert x.shape[0] == 2159 and len(yp) == 200000
    counts = np.bincount(yp)
    weights = torch.tensor(len(yp) / (18 * counts), device="cuda", dtype=torch.float32)
    xt = cuda(x)
    at = torch.tensor(adj.toarray(), device="cuda")
    yt = torch.tensor(f["tr"], device="cuda", dtype=torch.long)
    w = torch.zeros((x.shape[1], 18), device="cuda", requires_grad=True)
    b = torch.zeros(18, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.03)
    print("train", torch.cuda.get_device_name(), x.shape, adj.nnz, flush=True)
    for i in range(200):
        p = Path(f"cache/{i:03}.npz")
        for j in range(300):
            if p.exists() and (i == 199 or Path(f"cache/{i+1:03}.npz").exists()):
                try:
                    pool = sparse.load_npz(p)
                    break
                except (ValueError, OSError, EOFError):
                    pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"cache missing {i}")
        xp = cuda(pool)
        y = torch.tensor(
            yp[i * 1000 : i * 1000 + 1000], device="cuda", dtype=torch.long
        )
        opt.zero_grad(set_to_none=True)
        z = xt @ w
        official = F.cross_entropy(z - at @ z + b, yt)
        ext = F.cross_entropy(xp @ w + b, y, weight=weights)
        loss = 0.25 * official + 0.75 * ext + 1.5e-5 * w.square().sum()
        loss.backward()
        opt.step()
        if i >= 149:
            opt.param_groups[0]["lr"] = 0.03 * (0.1 + 0.9 * (199 - i) / 50)
        if (i + 1) % 10 == 0 or i == 0:
            print(
                "step",
                i + 1,
                "CE",
                round(official.item(), 4),
                round(ext.item(), 4),
                "sec",
                round(time.time() - t),
                flush=True,
            )
        if i + 1 in (60, 120, 200):
            assert torch.isfinite(loss)
            np.savez(
                f"checkpoint_{i+1}.npz",
                labels=labels,
                w=w.detach().cpu().numpy(),
                bias=b.detach().cpu().numpy(),
            )
    Path("linear_v2.npz").write_bytes(Path("checkpoint_200.npz").read_bytes())


def evaluate():
    import pandas as pd
    from infer import predict

    f = np.load("targets.npz")
    va = pd.read_parquet("official_val_540.parquet")
    x = sparse.load_npz("va.npz")
    adj = sparse.load_npz("va_neighbors.npz")
    y = f["va"]
    labels = f["labels"]
    assert np.array_equal(labels[y], va.model)
    results = {}
    preds = {}
    for k in (60, 120, 200):
        a = np.load(f"checkpoint_{k}.npz")
        raw = x @ a["w"]
        for name, z in [
            ("raw", raw + a["bias"]),
            ("simknn", raw - adj @ raw + a["bias"]),
        ]:
            key = f"v2_{k}_{name}"
            results[key] = metrics(y, z)
            preds[key] = z
    z, l = predict(va.text, ".")
    assert np.array_equal(l, labels) and np.allclose(
        z, preds["v2_200_simknn"], atol=2e-5
    )
    if not (Path("vocab.json").exists() and Path("portable_model.npz").exists()):
        print(json.dumps(results, indent=2))
        Path("metrics.json").write_text(json.dumps(results, indent=2))
        np.savez("eval.npz", labels=labels, y=y, ids=va.id.to_numpy(dtype=str), **preds)
        return
    from baseline import build_tfidf, predict_scores

    vocab = json.loads(Path("vocab.json").read_text(encoding="utf8"))
    old = np.load("portable_model.npz")
    perm = [old["classes"].tolist().index(name) for name in labels]
    X = build_tfidf(
        va.text.tolist(),
        vocab["char_vocab"],
        vocab["word_vocab"],
        old["char_idf"],
        old["word_idf"],
    )
    w, b = old["coef"][perm], old["intercept"][perm]
    z = X @ w.T
    preds["v1_raw"] = z + b
    preds["v1_simknn"] = z + b - adj @ (z + b)
    preds["v1_simknn_keep_bias"] = z - adj @ z + b
    preds["v1_kmeans"] = predict_scores(X, w, b, vocab["alpha"])
    for k in ["v1_raw", "v1_simknn", "v1_simknn_keep_bias", "v1_kmeans"]:
        results[k] = metrics(y, preds[k])
    a = preds["v1_kmeans"].argmax(1) == y
    c = preds["v2_200_simknn"].argmax(1) == y
    results["paired"] = dict(gain=int((~a & c).sum()), loss=int((a & ~c).sum()))
    print(json.dumps(results, indent=2))
    Path("metrics.json").write_text(json.dumps(results, indent=2))
    np.savez("eval.npz", labels=labels, y=y, ids=va.id.to_numpy(dtype=str), **preds)
    print("RELOAD_OK", flush=True)


if __name__ == "__main__":
    fit()
    evaluate()
