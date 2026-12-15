"""Plan one Kimi-K3 pass, borrowing GLM scores from the existing INT4 read.

The competition file is only touched by the notebook after a complete result.
This module is CPU-only and operates on arrays or small JSON manifests.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

# Manifest hashes refer to andy2709/kimi-k3-int3-t4 on Kaggle.
# The first seven parts use version 1. Only part 7 is at version 2.
PART_HASHES = [
    "6ce61fcdf88187fb8a280309a77e09363cc9a1de88b16d13ba8e6e3ef53707ea",
    "c440cb60f82fd86edc6cbc0d57ddea58ccad497eec9b702f9b61242b58f83629",
    "d4eb9e3b3cd996fbe87a74de147d9237f78a9b670dd5e310bd483ab51356b9b1",
    "ee950e2ac0d1317d6aab6e39ad90d762056af9b58f9e47a94ab913e06cd1c254",
    "e4b38e489f0f6a1e3be36dd6d626b70f347f2dca60ac7611bcf7b49be0251479",
    "56a2830fb6ad97eadc573ee4aca35e897a55a81979ce312502fc5d565e4b024b",
    "deb07444588388c887716df5d9b3e8d81e67ef67e86293b06fa8f6ba5ec925bb",
    "903694bcfee29a8f0d48ddabd690e2283ab601fb78dc8539f8a78511fb117155",
]
ARTIFACTS = {
    "kimi_prefix.txt": "5f7d2da75aa736421e82f0194ed57dad4915b5c15cc3f0fc4f0faf15b2564b7a",
    "kint3_fusion_d9i_top3_kp69.json": "d5d149fe04aac933245379828a41503efc38e37b83b9c06f7c6df9d93601162d",
    "kprobe_d9_69_c01.npz": "f132c238e109e4d783b7ac23c53a00521cc06a25597b38548c815536de410165",
}

PROBE_LAYER = 69
PROBE_WEIGHT = 0.10
GLM_POSITIONS_FOR_KIMI = 20_000
KIMI_POSITIONS = 104_000
PROBE_SECONDS = 3_000
FULL_SECONDS = 4_000
CONTRAST = "kint3_fusion_d9i_top3_kp69.json"
PROBE = "kprobe_d9_69_c01.npz"
PREFIX = "kimi_prefix.txt"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def verify_inputs(root=Path("/kaggle/input")):
    def find(relative, name):
        paths = [root / relative / name, root / name]
        return next(p for p in paths if p.is_dir())

    model = find("models/andy2709", "kimi-k3-int3-t4")
    roots = []
    shards = set()
    for i, expected in enumerate(PART_HASHES):
        version = 2 if i == 7 else 1
        paths = [
            p
            for p in model.glob(f"*/int3-t4-p{i}/{version}")
            if p.parent.parent.name.lower() == "pytorch"
        ]
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one mount for Kimi part {i}")
        part = paths[0]
        manifest = part / "manifest.json"
        if digest(manifest) != expected:
            raise ValueError(f"Unexpected Kimi part {i}")
        spec = json.loads(manifest.read_bytes())
        for path in part.glob("*.safetensors"):
            if path.name in shards or path.stat().st_size != spec[path.name]["bytes"]:
                raise ValueError(f"Invalid Kimi shard {path.name}")
            shards.add(path.name)
        if not i:
            for name in ("config.json", "tiktoken.model"):
                if digest(part / name) != spec[name]["sha256"]:
                    raise ValueError(f"Unexpected Kimi {name}")
        roots.append(part)
    if shards != {f"model-{i:05}-of-00094.safetensors" for i in range(1, 95)}:
        raise ValueError("Expected 94 unique Kimi shards")

    data = find("datasets/siddhantrajhans", "name-that-llm-pipeline-code")
    weights = find("datasets/siddhantrajhans", "name-that-llm-pipeline-weights")
    for name, expected in ARTIFACTS.items():
        if digest((weights if name == PROBE else data) / name) != expected:
            raise ValueError(f"Unexpected Kimi input {name}")
    return roots, data, weights


def kimi_margin(z, labels):
    k = labels.index("kimi-k3")
    against = np.delete(z, k, axis=1).max(axis=1)
    rank = 1 + np.sum(z > z[:, k, None], axis=1)
    return rank, np.abs(z[:, k] - against)


def shared_priority(scores, labels, order):
    """Preserve the first fifth. Reorder the rest with a flatter two-GLM mass."""
    if not np.isfinite(scores).all() or scores.shape != (len(order), 18):
        raise ValueError("Invalid GLM priority scores")
    glm = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    cut = int(0.20 * len(order))
    tail = order[cut:]
    values = scores[tail]
    weights = np.exp(0.60 * (values - values.max(axis=1, keepdims=True)))
    mass = weights[:, glm].sum(1) / weights.sum(1)
    return np.concatenate([order[:cut], tail[np.argsort(-mass, kind="stable")]])


def extra_references(frame, z, labels, main, tokenizer, capacity):
    """Spend only unallocated GLM positions. Keep the original Flash queue first."""
    if capacity < 2:
        return [], []
    rank, margin = kimi_margin(z, labels)
    candidate = rank <= 3
    candidate[main] = False
    eligible = np.flatnonzero(candidate)
    order = eligible[np.argsort(margin[eligible], kind="stable")]
    indices, answers = [], []
    for row, tokens in zip(
        order,
        tokenizer.encode_batch(frame.text.iloc[order].tolist(), add_special_tokens=False),
        strict=True,
    ):
        ids = tokens.ids[:512]
        if len(ids) < 17:
            continue
        if len(ids) + 1 > capacity:
            break
        indices.append(int(row))
        answers.append(ids)
        capacity -= len(ids) + 1
    return indices, answers


def row_digest(ids, texts):
    """Make a stale ID or passage a cache miss, including changes to trailing spaces."""
    h = hashlib.sha256()
    for row in zip(ids, texts, strict=True):
        h.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def reference_stats(values):
    lp = np.asarray(values, dtype=float)
    if lp.ndim != 1 or len(lp) <= 16 or not np.isfinite(lp).all() or lp.max() > 0.001:
        raise ValueError("The likelihood contrast needs at least 17 valid tokens")
    return [lp.mean(), lp[16:].mean()]


def save_reference(path, frame, rows, scores):
    keep = [(i, reference_stats(x[:, 0])) for i, x in zip(rows, scores, strict=True) if len(x) > 16]
    if not keep:
        return
    rows, values = zip(*keep)
    file = path.with_suffix(".new.npz")
    np.savez(
        file,
        digest=np.array(row_digest(frame.id, frame.text)),
        rows=np.array(rows, dtype=np.int64),
        mean_tail=np.array(values),
    )
    file.replace(path)


def load_reference(path, frame):
    result = np.full((len(frame), 2), np.nan)
    if not path.is_file():
        return result
    with np.load(path, allow_pickle=False) as saved:
        rows, stats = saved["rows"], saved["mean_tail"]
        if str(saved["digest"].item()) != row_digest(frame.id, frame.text):
            raise ValueError("The cached GLM rows do not match this test file")
        if (
            rows.dtype.kind not in "iu"
            or rows.ndim != 1
            or len(np.unique(rows)) != len(rows)
            or np.any(rows < 0)
            or np.any(rows >= len(frame))
            or stats.shape != (len(rows), 2)
            or not np.isfinite(stats).all()
            or np.any(stats > 0.001)
        ):
            raise ValueError("Invalid GLM statistics")
        result[rows] = stats
    return result


def decision_scores(refined, base, labels, posterior=None):
    """Recover the logits used immediately before the typography checks.

    Keep GLM winners and GLM reversals out of this pass. Family odds act only
    inside the original family and when the margin was below 0.8.
    """
    family = np.array([c.split("-")[0] for c in labels])
    initial = base.argmax(1)
    scores = refined.copy()
    locked = family[initial] == "glm"
    if posterior is None:
        return scores, locked
    locked |= family[posterior.argmax(1)] == "glm"
    delta = posterior - base
    adjusted = refined.copy()
    for name in ("claude", "gpt", "gemini"):
        group = np.flatnonzero(family == name)
        d = delta[:, group]
        adjusted[:, group] += 0.55 * np.clip(d - d.mean(1, keepdims=True), -3.0, 3.0)
    top = np.sort(refined, axis=1)[:, -2:]
    same = family[refined.argmax(1)] == family[adjusted.argmax(1)]
    use = same & ((top[:, 1] - top[:, 0]) < 0.8)
    scores[use] = adjusted[use]
    scores[locked] = posterior[locked]
    return scores, locked


def can_write(label, text):
    if " — " in text and label not in {
        "claude-opus-4-6",
        "claude-opus-5",
        "glm-5.3",
        "glm-5.3-flash",
    }:
        return False
    if "—" in text and label.startswith("gemini-"):
        return False
    if label.startswith(("glm-", "claude-")) and any(c in text for c in "’‘“”"):
        return False
    return True


def candidates(z, labels, current, locked, reference):
    """Read near Kimi decisions first. Fill spare positions with other small margins."""
    order = np.argsort(-z, axis=1, kind="stable")
    a, b = order[:, 0], order[:, 1]
    i = np.arange(len(z))
    gap = z[i, a] - z[i, b]
    rank, margin = kimi_margin(z, labels)
    family = np.array([c.split("-")[0] for c in labels])
    siblings = np.array([x.startswith("gpt-5.") for x in labels])
    allowed = (~locked) & (current == a) & (family[a] != "glm") & (family[b] != "glm")
    near = (rank <= 3) & (margin < 2.0) & allowed
    extra = (gap < 1.0) & ~(siblings[a] & siblings[b]) & allowed & ~near
    contrast = near & np.isfinite(reference).all(1)

    def ordered(mask, value):
        rows = np.flatnonzero(mask)
        return rows[np.argsort(value[rows], kind="stable")]

    queue = np.concatenate((ordered(near, margin), ordered(extra, gap)))
    return queue, contrast


def probe_logits(states, weights):
    """Apply the released layer-69 classifier, preserving its label order."""
    z = np.asarray(states, dtype=float)
    if z.ndim != 2 or z.shape[1] != 7168 or not np.isfinite(z).all():
        raise ValueError("Unexpected pooled states")
    with np.load(weights / PROBE, allow_pickle=False) as p:
        standard = (z - p["mu"]) / p["sd"]
        low = (standard - p["pmean"]) @ p["comps"].T
        logits = low @ p["coef"].T + p["icpt"]
    if logits.shape != (len(z), 18) or not np.isfinite(logits).all():
        raise ValueError("Invalid probe output")
    return logits - logits.mean(1, keepdims=True)


def contrast_shift(kimi, glm, spec):
    """Order the four averages exactly as they were fitted, Kimi then GLM."""
    if spec["features"] != [
        [model, stat]
        for model in ("kint3", "glm53q3")
        for stat in ("chatc_mean", "chatc_tail_mean")
    ]:
        raise ValueError("Unexpected contrast features")
    if spec["tail_from"] != 16 or spec["target"] != ["kimi-k3"] or spec["topk"] != 3:
        raise ValueError("Unexpected contrast settings")
    v = (np.column_stack((kimi, glm)) - np.asarray(spec["mean"])) / np.asarray(spec["scale"])
    d = v @ np.asarray(spec["W"])
    if not np.isfinite(d).all() or d.shape != (len(kimi), 18):
        raise ValueError("Invalid likelihood shift")
    return d


def update(frame, labels, scores, current, locked, selected, probe, shift, contrast):
    """Restrict the vote to the original top two and a paired Kimi challenger."""
    n = len(scores)
    if (
        scores.shape != (n, 18)
        or len(labels) != 18
        or len(set(labels)) != 18
        or selected.ndim != 1
        or selected.dtype.kind not in "iu"
        or len(set(selected.tolist())) != len(selected)
        or np.any(selected < 0)
        or np.any(selected >= n)
        or len(frame) != n
    ):
        raise ValueError("Bad IDs, labels or score shape")
    if (
        probe.shape != shift.shape
        or probe.shape != (len(selected), 18)
        or contrast.shape != (len(selected),)
    ):
        raise ValueError("Bad vote shape")
    if not np.isfinite(probe).all() or not np.isfinite(shift).all():
        raise ValueError("Non-finite vote")
    k = labels.index("kimi-k3")
    if np.any(np.delete(shift, k, axis=1) != 0.0) or np.any(shift[~contrast] != 0.0):
        raise ValueError("Unexpected change outside paired Kimi rows")
    out = current.copy()
    order = np.argsort(-scores, axis=1, kind="stable")
    delta = PROBE_WEIGHT * probe + shift
    for pos, i in enumerate(selected):
        a, b = order[i, :2]
        if locked[i] or a != current[i] or labels[a].startswith("glm-"):
            continue
        options = [a, b]
        if contrast[pos] and k not in options and order[i, 2] == k:
            options.append(k)
        valid = [
            j
            for j in options
            if j == a
            or (not labels[j].startswith("glm-") and can_write(labels[j], frame.text.iloc[i]))
        ]
        vote = scores[i, valid] + delta[pos, valid]
        out[i] = valid[int(vote.argmax())]
    changes = np.count_nonzero(out != current)
    if changes > 0.25 * len(selected) or changes > 0.08 * n:
        raise ValueError("Too many changes from one optional reader")
    return out
