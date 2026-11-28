import numpy as np


RECALL_K = (1, 3, 5, 10)


def retrieval_hits(candidates, targets, valid, cell_px):
    delta = targets[:, None] - candidates
    half = cell_px / 2
    return {
        "same_cell": ((delta >= -half) & (delta < half)).all(axis=-1) & valid,
        "code_rule": (np.linalg.norm(delta, axis=-1) <= np.sqrt(2) * cell_px) & valid,
    }


def random_recall(hits, valid):
    available = valid.sum(axis=1)
    matches = hits.sum(axis=1)
    miss = np.ones(len(valid))
    result = {}
    for rank in range(max(RECALL_K)):
        remaining = available - rank
        misses_left = np.maximum(remaining - matches, 0)
        miss *= np.divide(misses_left, remaining, out=np.ones(len(valid)), where=remaining > 0)
        if rank + 1 in RECALL_K:
            result[str(rank + 1)] = float((1 - miss).mean())
    return result


def nms_order(scores, candidates, valid, count, radius_px):
    """Greedy non-maximum suppression for one query: best cell first, then skip every cell whose centre is within
    radius_px of a kept cell on both axes (a square neighbourhood). Returns at most count candidate indices."""
    keep = []
    for i in np.argsort(np.where(valid, -scores, np.inf), kind="stable"):
        if not valid[i] or len(keep) == count:
            break
        if all(np.abs(candidates[i] - candidates[j]).max() > radius_px for j in keep):
            keep.append(int(i))
    return keep


def ranked_hits(hits, scores, valid, candidates=None, nms_radius_px=0):
    if nms_radius_px > 0:
        picked = np.zeros((len(hits), max(RECALL_K)), dtype=bool)  # fewer kept cells than K count as misses
        for row in range(len(hits)):
            keep = nms_order(scores[row], candidates[row], valid[row], max(RECALL_K), nms_radius_px)
            picked[row, :len(keep)] = hits[row][keep]
        cumulative = np.maximum.accumulate(picked, axis=1)
        return {str(k): cumulative[:, k - 1] for k in RECALL_K}
    order = np.argsort(np.where(valid, -scores, np.inf), axis=1, kind="stable")[:, :max(RECALL_K)]
    cumulative = np.maximum.accumulate(np.take_along_axis(hits, order, axis=1), axis=1)
    return {str(k): cumulative[:, min(k, order.shape[1]) - 1] for k in RECALL_K}


def participation_ratio(embeddings):
    array = np.asarray(embeddings, dtype=np.float64)
    if len(array) < 2:
        return 0.0
    centered = array - array.mean(axis=0, keepdims=True)
    spectrum = np.linalg.eigvalsh(centered.T @ centered)
    spectrum = np.maximum(spectrum, 0)
    power = np.dot(spectrum, spectrum)
    return float(spectrum.sum() ** 2 / power) if power > 0 else 0.0


def paired_recall(real, control, windows, seed, block_seconds=10.0, trials=9999):
    difference = real.astype(np.int8) - control.astype(np.int8)
    starts = {}
    grouped = {}
    for window, score in zip(windows, difference):
        run = window["run"]
        timestamp = window["timestamp"]
        start = starts.setdefault(run, timestamp)
        block = (run, int((timestamp - start) // block_seconds))
        grouped[block] = grouped.get(block, 0) + int(score)
    blocks = np.array(list(grouped.values()), dtype=np.int64)
    rng = np.random.default_rng(seed)
    expected = int(difference.sum())
    greater = sum(
        np.count_nonzero((2 * rng.integers(0, 2, (batch, len(blocks))) - 1) @ blocks >= expected)
        for batch in [512] * (trials // 512) + [trials % 512]
    )
    return {
        "real_minus_control": float(difference.mean()),
        "one_sided_block_permutation_p": float((greater + 1) / (trials + 1)),
        "blocks": len(blocks),
        "block_seconds": block_seconds,
    }


def derangement(count, seed):
    if count < 2:
        raise ValueError("Permutation control needs at least two distinct windows")
    order = np.random.default_rng(seed).permutation(count)
    result = np.empty_like(order)
    result[order] = np.roll(order, 1)
    return result
