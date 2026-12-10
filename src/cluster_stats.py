r"""Resampling statistics that respect the structure of this dataset.

Four facilities, all built on one generic bootstrap so that every number in Phase 2b is
produced by the same machinery and differences between them are differences of design, not
of implementation.

WHY A CLUSTERED BOOTSTRAP IS NEEDED. Some predictors are per-POSITION, not per-substitution:
model entropy, alignment column entropy, sequence index, and distance to the active site all
assign one value to every substitution at a residue. The 58 resistance substitutions sit at
only 41 positions. Resampling substitutions independently therefore treats correlated
observations as independent and produces intervals that are too narrow. Resampling POSITIONS
and taking all of their substitutions is the correct unit of independence for those
predictors, and it widens the intervals it should widen.

WHY STRATIFIED AND MATCHED AREAS UNDER THE CURVE ARE NEEDED. If the positive class is
clustered along some nuisance variable -- sequence position, wild-type amino acid -- then any
predictor correlated with that variable is credited for the clustering rather than for
biology. Comparing only within strata, or only against nearby comparators, removes that
credit.

All score arrays must be oriented so that HIGHER means "more likely to be in the positive
class".
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

__all__ = ["auc", "stratified_auc", "matched_auc", "matched_coverage", "boot_stat", "auc_ci",
           "paired_diff", "paired_matched_diff", "stratified_auc_ci", "matched_auc_ci",
           "residualize", "residual_auc", "residual_auc_ci", "paired_residual_diff",
           "equivalence"]


# -------------------- point estimates

def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the ROC curve, or not-a-number if a class is absent.

    Computed through the rank identity rather than by building a curve. It agrees with
    scikit-learn's roc_auc_score to machine precision, ties included, and is about eight
    times faster -- which matters because every interval here is a bootstrap of thousands of
    replicates and this is the inner loop.
    """
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stratified_auc(y: np.ndarray, s: np.ndarray, strata: np.ndarray) -> float:
    """Area under the curve computed only within strata, then pooled.

    Every positive is compared only against negatives in the same stratum, and the
    comparisons are pooled with weight n_positive * n_negative -- the stratified
    Mann-Whitney statistic. A predictor that merely tracks the stratifying variable scores
    0.5 here, because that variable is held constant inside every comparison.
    """
    num = den = 0.0
    for v in np.unique(strata):
        m = strata == v
        yp, sp = y[m], s[m]
        p, n = sp[yp], sp[~yp]
        if not len(p) or not len(n):
            continue
        d = p[:, None] - n[None, :]
        num += float((d > 0).sum() + 0.5 * (d == 0).sum())
        den += float(len(p) * len(n))
    return num / den if den else float("nan")


def matched_auc(y: np.ndarray, s: np.ndarray, pos_index: np.ndarray, window: int = 10,
                exclude_same_position: bool = True) -> float:
    """Area under the curve against position-matched comparators only.

    Each positive is compared only with negatives whose residue lies within `window`
    residues of its own. By default a negative at the IDENTICAL residue is excluded, so the
    question asked is "among nearby but different residues, does the predictor rank the
    resistance substitution higher?". Positives with no comparator in range are dropped and
    the count is recoverable by the caller through `matched_coverage`.
    """
    core = _matched_core(y, pos_index, window, exclude_same_position)
    return float("nan") if core is None else _matched_apply(s, *core)


def _matched_core(y, pos_index, window, exclude_same_position):
    """The comparator mask, which depends on positions only and never on the scores."""
    p, n = np.flatnonzero(y), np.flatnonzero(~y)
    if not len(p) or not len(n):
        return None
    gap = np.abs(pos_index[p][:, None] - pos_index[n][None, :])
    ok = gap <= window
    if exclude_same_position:
        ok &= gap > 0
    return p, n, ok, ok.sum(axis=1)


def _matched_apply(s, p, n, ok, cnt) -> float:
    d = s[p][:, None] - s[n][None, :]
    wins = np.where(ok, (d > 0).astype(float) + 0.5 * (d == 0), 0.0).sum(axis=1)
    use = cnt > 0
    if not use.any():
        return float("nan")
    return float((wins[use] / cnt[use]).mean())


def matched_coverage(y: np.ndarray, pos_index: np.ndarray, window: int = 10,
                     exclude_same_position: bool = True) -> tuple[int, int, float]:
    """(positives with a comparator, total positives, mean comparators per positive)."""
    p, n = np.flatnonzero(y), np.flatnonzero(~y)
    gap = np.abs(pos_index[p][:, None] - pos_index[n][None, :])
    ok = gap <= window
    if exclude_same_position:
        ok &= gap > 0
    cnt = ok.sum(axis=1)
    return int((cnt > 0).sum()), int(len(p)), float(cnt[cnt > 0].mean() if (cnt > 0).any() else 0)


# --------------------------------------------------------------------------- the bootstrap

def _plan(y: np.ndarray, groups: np.ndarray | None) -> list[tuple[str, object]]:
    """Precompute the resampling units once, per class.

    Building the cluster-to-rows mapping inside the replicate loop costs more than the
    statistic being bootstrapped, so it is built once here and only the draw happens per
    replicate.
    """
    plan: list[tuple[str, object]] = []
    for m in (y, ~y):
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        if groups is None:
            plan.append(("plain", idx))
        else:
            g = groups[idx]
            order = np.argsort(g, kind="stable")
            idx_sorted, gs = idx[order], g[order]
            starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
            plan.append(("clustered", np.split(idx_sorted, starts[1:])))
    return plan


def _draw(rng, plan) -> np.ndarray:
    """Indices for one bootstrap replicate, resampled within each class.

    For a clustered plan, whole clusters are drawn with replacement and all of their rows
    taken. Otherwise individual rows are drawn.
    """
    out = []
    for kind, payload in plan:
        if kind == "plain":
            out.append(rng.choice(payload, len(payload), replace=True))
        else:
            k = len(payload)
            out.append(np.concatenate([payload[j] for j in rng.integers(0, k, k)]))
    return np.concatenate(out)


def boot_stat(stat_fn, y: np.ndarray, groups: np.ndarray | None = None, n_boot: int = 2000,
              seed: int = 0) -> dict:
    """Percentile interval for any statistic of a set of row indices.

    `stat_fn(indices) -> float`. Replicates returning not-a-number are discarded, and the
    number kept is reported so that a statistic which frequently fails cannot hide.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(bool)
    obs = stat_fn(np.arange(len(y)))
    plan = _plan(y, None if groups is None else np.asarray(groups))
    vals = []
    for _ in range(n_boot):
        v = stat_fn(_draw(rng, plan))
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 50:
        return {"est": float(obs), "lo": float("nan"), "hi": float("nan"),
                "n_boot_used": len(vals), "boots": np.array(vals)}
    a = np.array(vals)
    lo, hi = np.percentile(a, [2.5, 97.5])
    return {"est": float(obs), "lo": float(lo), "hi": float(hi),
            "n_boot_used": len(a), "boots": a}


def _p_two_sided(boots: np.ndarray, null: float = 0.0) -> float:
    """Two-sided bootstrap p-value against a null value, floored at the resolution limit."""
    if not len(boots):
        return float("nan")
    return float(max(2 * min((boots <= null).mean(), (boots >= null).mean()), 1 / len(boots)))


# --------------------------------------------------------------------------- wrappers

def auc_ci(y, s, groups=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Area under the curve with a substitution-level or position-clustered interval."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    r = boot_stat(lambda i: auc(y[i], s[i]), y, groups, n_boot, seed)
    r.pop("boots", None)
    r["auc"] = r.pop("est")
    r["n_pos"], r["n_neg"] = int(y.sum()), int((~y).sum())
    r["n_pos_clusters"] = int(len(np.unique(np.asarray(groups)[y]))) if groups is not None else None
    return r


def paired_diff(y, a, b, groups=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """AUC(a) - AUC(b) on identical samples, with an interval and a two-sided p-value."""
    y = np.asarray(y).astype(bool)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    r = boot_stat(lambda i: auc(y[i], a[i]) - auc(y[i], b[i]), y, groups, n_boot, seed)
    boots = r.pop("boots")
    return {"diff": r["est"], "lo": r["lo"], "hi": r["hi"], "p": _p_two_sided(boots),
            "n_boot_used": r["n_boot_used"], "boots": boots}


def stratified_auc_ci(y, s, strata, groups=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Within-strata area under the curve with an interval."""
    y = np.asarray(y).astype(bool)
    s, strata = np.asarray(s, dtype=float), np.asarray(strata)
    r = boot_stat(lambda i: stratified_auc(y[i], s[i], strata[i]), y, groups, n_boot, seed)
    r.pop("boots", None)
    r["auc"] = r.pop("est")
    return r


def matched_auc_ci(y, s, pos_index, window: int = 10, exclude_same_position: bool = True,
                   n_boot: int = 2000, seed: int = 0) -> dict:
    """Position-matched area under the curve, bootstrapped over positions (always clustered).

    The matching is positional, so the resampling unit must be positional too.
    """
    y = np.asarray(y).astype(bool)
    s, pos_index = np.asarray(s, dtype=float), np.asarray(pos_index)
    r = boot_stat(lambda i: matched_auc(y[i], s[i], pos_index[i], window,
                                        exclude_same_position),
                  y, pos_index, n_boot, seed)
    r.pop("boots", None)
    r["auc"] = r.pop("est")
    used, total, mean_comp = matched_coverage(y, pos_index, window, exclude_same_position)
    r["n_pos_matched"], r["n_pos_total"], r["mean_comparators"] = used, total, mean_comp
    return r


def residualize(s: np.ndarray, cov: np.ndarray, degree: int = 3) -> np.ndarray:
    """Strip the smooth dependence of a predictor on a nuisance covariate.

    WHY THIS EXISTS. Caliper matching on a skewed covariate is biased. A window centred on a
    positive's own covariate value collects more comparators from whichever side is more
    densely populated, so a predictor that is a monotone function of the covariate keeps an
    advantage even though the covariate was supposedly held constant. The symptom is that the
    covariate itself does not score 0.5 under its own matching, which is exactly what we
    observed (0.622 instead of 0.500 for active-site proximity under a 3-angstrom caliper).

    This removes the covariate instead of conditioning on it. Both variables are rank
    transformed, a low-order polynomial is fitted, and the residual is returned. The fit uses
    no labels, so nothing leaks. The calibration guarantee is exact and checkable: for the
    covariate itself the residual is numerically zero, so its area under the curve is 0.5.
    """
    n = len(s)
    if n < degree + 2:
        return np.zeros(n)
    rs = rankdata(s) / (n + 1.0)
    rc = rankdata(cov) / (n + 1.0)
    if np.ptp(rs) == 0 or np.ptp(rc) == 0:
        return np.zeros(n)
    coef = np.polyfit(rc, rs, degree)
    res = rs - np.polyval(coef, rc)
    # When the predictor IS a monotone function of the covariate, the fit absorbs it and the
    # residual is zero up to floating-point error -- around 1e-15 on this unit rank scale.
    # Left alone, rankdata would resolve that noise into an arbitrary ordering and return a
    # spurious area under the curve instead of the 0.5 the calibration requires, so residuals
    # below the precision of the scale are snapped to an exact tie.
    res[np.abs(res) < 1e-9] = 0.0
    return res


def residual_auc(y: np.ndarray, s: np.ndarray, cov: np.ndarray, degree: int = 3) -> float:
    """Area under the curve of a predictor once a nuisance covariate has been removed."""
    return auc(y, residualize(s, cov, degree))


def residual_auc_ci(y, s, cov, degree: int = 3, groups=None, n_boot: int = 2000,
                    seed: int = 0) -> dict:
    """Residual area under the curve with an interval; the fit is redone in every replicate."""
    y = np.asarray(y).astype(bool)
    s, cov = np.asarray(s, dtype=float), np.asarray(cov, dtype=float)
    r = boot_stat(lambda i: residual_auc(y[i], s[i], cov[i], degree), y, groups, n_boot, seed)
    r.pop("boots", None)
    r["auc"] = r.pop("est")
    return r


def paired_residual_diff(y, a, b, cov, degree: int = 3, groups=None, n_boot: int = 2000,
                         seed: int = 0) -> dict:
    """Difference of two residual areas under the curve, on identical samples."""
    y = np.asarray(y).astype(bool)
    a, b, cov = (np.asarray(v, dtype=float) for v in (a, b, cov))

    def stat(i):
        return (residual_auc(y[i], a[i], cov[i], degree)
                - residual_auc(y[i], b[i], cov[i], degree))

    r = boot_stat(stat, y, groups, n_boot, seed)
    boots = r.pop("boots")
    return {"diff": r["est"], "lo": r["lo"], "hi": r["hi"], "p": _p_two_sided(boots),
            "n_boot_used": r["n_boot_used"], "boots": boots}


def paired_matched_diff(y, a, b, pos_index, window: int | float = 10,
                        exclude_same_position: bool = True, n_boot: int = 2000,
                        seed: int = 0) -> dict:
    """matched_auc(a) - matched_auc(b) on identical samples, bootstrapped over clusters.

    The matched comparison is what the difference should be taken on once the positive class
    is known to be shifted along `pos_index`: both predictors are then judged against the
    same restricted comparator sets, so neither can be credited for the shift.
    """
    y = np.asarray(y).astype(bool)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    pos_index = np.asarray(pos_index)

    def stat(i):
        core = _matched_core(y[i], pos_index[i], window, exclude_same_position)
        if core is None:
            return float("nan")
        return _matched_apply(a[i], *core) - _matched_apply(b[i], *core)

    r = boot_stat(stat, y, pos_index, n_boot, seed)
    boots = r.pop("boots")
    return {"diff": r["est"], "lo": r["lo"], "hi": r["hi"], "p": _p_two_sided(boots),
            "n_boot_used": r["n_boot_used"], "boots": boots}


def equivalence(boots: np.ndarray, observed: float, margin: float) -> dict:
    """Two one-sided equivalence test, run off a bootstrap distribution of a difference.

    Equivalence at `margin` is declared only if the 90 per cent interval of the difference
    lies entirely inside (-margin, +margin), which is the interval-inclusion form of the two
    one-sided tests. The widest difference the data remain consistent with is also returned,
    because that is the number an underpowered comparison should be reported with: it says
    what has NOT been ruled out, where a non-significant p-value says nothing.
    """
    if not len(boots):
        return {"equivalent": False, "lo90": float("nan"), "hi90": float("nan"),
                "margin": margin, "largest_consistent": float("nan")}
    lo, hi = np.percentile(boots, [5, 95])
    return {"equivalent": bool(lo > -margin and hi < margin), "lo90": float(lo),
            "hi90": float(hi), "margin": float(margin),
            "largest_consistent": float(max(abs(lo), abs(hi))),
            "observed": float(observed)}
