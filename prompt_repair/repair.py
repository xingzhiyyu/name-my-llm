"""Extend incomplete text clusters using mutual lexical neighbours and shared witnesses."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def repair(texts, clusters, capacity=18, *, guarded=True):
    """Never split a seed cluster. Require a triangle of evidence for every new edge."""
    n = len(texts)
    assigned = set()
    seeds = []
    for group in clusters:
        ids = set(map(int, group))
        if (not ids or len(ids) != len(group) or min(ids) < 0 or max(ids) >= n
                or len(ids) > capacity or not assigned.isdisjoint(ids)):
            raise ValueError("Expected disjoint, bounded seed clusters")
        seeds.append(ids)
        assigned.update(ids)
    # Only rescue fragments when most rows already have a large peer group.
    # Thin batches leave too many unrelated topics among the nearest neighbours.
    dense = sum(len(g) for g in seeds if len(g) >= 2 * capacity / 3)
    if (n < 3 or (guarded and dense <= n / 2)
            or sum(len(g) for g in seeds if len(g) == capacity) == n):
        return [np.sort(g) for g in clusters if len(g) > 1]

    # Fit on the complete inference batch so full groups can still compete for neighbours.
    try:
        x = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english",
                            sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    except ValueError as exc:
        if not any(s in str(exc) for s in ("empty vocabulary", "no terms remain")):
            raise
        return [np.sort(g) for g in clusters if len(g) > 1]

    groups = [{i} for i in range(n)]
    for seed in seeds:
        for i in seed:
            groups[i] = seed
    active = [i for i in range(n) if len(groups[i]) < capacity]
    neighbors = {}
    for start in range(0, len(active), 256):
        idx = active[start:start + 256]
        block = (x[idx] @ x.T).toarray()
        for i, row in zip(idx, block):
            row[i] = 0
            top = np.argpartition(-row, min(n, capacity) - 1)[:capacity-1]
            neighbors[i] = {int(j): float(row[j]) for j in top if row[j] >= .075}

    anchors = {min(g) for g in seeds if len(g) >= 4}
    edges = []
    for i, near in neighbors.items():
        for j, sim in near.items():
            if j <= i or j not in neighbors or i not in neighbors[j] or sim < .105:
                continue
            shared = len(near.keys() & neighbors[j].keys())
            if shared >= 2:
                edges.append((sim * np.sqrt(shared), i, j))
    for _, i, j in sorted(edges, reverse=True):
        left, right = groups[i], groups[j]
        if left is right or len(left) + len(right) > capacity:
            continue
        if guarded and not anchors.isdisjoint(left) and not anchors.isdisjoint(right):
            continue
        # Reject bridges whose endpoints are the only similar rows across two blocks.
        small, large = sorted([left, right], key=len)
        support = [sum(jj in neighbors[ii] for jj in large) for ii in small]
        if np.mean(np.array(support) >= min(2, len(large))) < .5:
            continue
        union = left | right
        for member in union:
            groups[member] = union
    def isolated(g):
        # Two distinct prompts may share the same subject. Reject contested blocks
        # using all strong neighbours, including those locked in completed groups.
        for i in g:
            near = neighbors[i]
            total = sum(near.values())
            inside = sum(sim for j, sim in near.items() if j in g)
            if not total or inside < .75 * total:
                return False
        return True

    output = []
    for i, g in enumerate(groups):
        if len(g) <= 1 or i != min(g):
            continue
        if guarded and (len(g) < 2 * capacity / 3 or (i in neighbors and not isolated(g))):
            output.extend(np.array(sorted(seed)) for seed in seeds if seed <= g and len(seed) > 1)
        else:
            output.append(np.array(sorted(g)))
    return output
