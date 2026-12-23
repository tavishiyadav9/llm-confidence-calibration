"""Calibration metrics computed from the scores of all four options."""
import numpy as np


def softmax(scores, temperature=1.0):
    z = np.asarray(scores, dtype=float) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def answers(scores, temperature=1.0):
    """Chosen option and its confidence. The choice is always the top score."""
    p = softmax(scores, temperature)
    choice = p.argmax(axis=1)
    return choice, p[np.arange(len(p)), choice]


def ece(confidence, correct, bins=10):
    """Expected calibration error. Every prediction falls in a bin, 1.0 included."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = np.bincount(index, weights=confidence - correct, minlength=bins)
    return float(np.abs(gaps).sum() / len(confidence))


def auroc(confidence, correct):
    """Chance that a right answer has higher confidence than a wrong one."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    right, wrong = int(correct.sum()), int((~correct).sum())
    if not right or not wrong:
        return float("nan")
    _, inverse, counts = np.unique(confidence, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[correct].sum() - right * (right + 1) / 2) / (right * wrong))


def summarize(scores, key, bins=10, high=0.9, temperature=1.0):
    key = np.asarray(key)
    choice, conf = answers(scores, temperature)
    correct = choice == key
    sure = conf >= high
    return {
        "questions": len(key),
        "accuracy": float(correct.mean()),
        "ece": ece(conf, correct, bins),
        "auroc": auroc(conf, correct),
        "brier": float(((conf - correct) ** 2).mean()),
        "mean_confidence": float(conf.mean()),
        "sure_and_wrong": float((sure & ~correct).mean()),
        "sure_and_right": float((sure & correct).mean()),
        "wrong_when_sure": float((~correct)[sure].mean()) if sure.any() else None,
        "answers_by_letter": np.bincount(choice, minlength=4).tolist(),
        "key_by_letter": np.bincount(key, minlength=4).tolist(),
    }


def fit_temperature(scores, key):
    """Temperature with the lowest log loss, found on a fine grid."""
    key = np.asarray(key)
    grid = np.exp(np.linspace(np.log(0.05), np.log(100), 1500))
    losses = [-np.log(np.clip(softmax(scores, t)[np.arange(len(key)), key], 1e-12, 1)).mean()
              for t in grid]
    return float(grid[int(np.argmin(losses))])


def temperature_split(n, share=0.3, seed=42):
    order = np.random.default_rng(seed).permutation(n)
    cut = int(n * share)
    return np.sort(order[:cut]), np.sort(order[cut:])


def paired_bootstrap(scores_a, scores_b, key, metric, repeats=2000, seed=42, **options):
    """Difference b minus a in one metric, with a 95% interval, on the same questions."""
    scores_a, scores_b, key = map(np.asarray, (scores_a, scores_b, key))
    rng = np.random.default_rng(seed)

    def difference(i):
        return (summarize(scores_b[i], key[i], **options)[metric]
                - summarize(scores_a[i], key[i], **options)[metric])

    draws = [difference(rng.integers(0, len(key), len(key))) for _ in range(repeats)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return {"difference": float(difference(np.arange(len(key)))),
            "low": float(low), "high": float(high)}
