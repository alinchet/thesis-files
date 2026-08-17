#!/usr/bin/env python3
"""Phase B: fit mixture -> BPB regression, then solve for the optimal mixture.

Model (log-linear, following Data Mixing Laws / RegMix / Olmix):

    log BPB_L(p) = b_L + a_L . p          for each language L in {en, fr, de}

Fitted by ridge regression over the swarm. Because sum(p) = 1 the design
matrix is rank-deficient by one; the ridge penalty on the slopes resolves it.

Solve:

    minimise   sum_L  w_L * exp(b_L + a_L . p)
    subject to p >= 0,  sum(p) = 1,  p_j <= k * N_j / R

exp() of an affine expression is convex and a nonnegative weighted sum of
convex functions is convex, so this is a convex program: CVXPY returns the
global optimum, with no local-minimum concern.

Usage:
    python solve_mixture.py --demo                      # synthetic end-to-end test
    python solve_mixture.py --swarm swarm.json --tokens tokens.json
"""

import argparse
import json
import math

import numpy as np

try:
    import cvxpy as cp
except ImportError:
    cp = None

LANGS = ["en", "fr", "de"]


# --------------------------------------------------------------------------
# regression
# --------------------------------------------------------------------------

def fit_loglinear(P, y, ridge=1e-3):
    """Fit log y = b + a.p. Returns (b, a). Intercept is not penalised."""
    K, m = P.shape
    X = np.hstack([np.ones((K, 1)), P])
    P_pen = np.eye(m + 1) * ridge
    P_pen[0, 0] = 0.0
    coef = np.linalg.solve(X.T @ X + P_pen, X.T @ np.log(y))
    return coef[0], coef[1:]


def cross_validate(P, Y, folds=5, ridge=1e-3, seed=0):
    """K-fold CV. Returns per-language Pearson r and RMSE on held-out BPB."""
    K = P.shape[0]
    order = np.random.default_rng(seed).permutation(K)
    pred = np.zeros_like(Y)
    for f in range(folds):
        test = order[f::folds]
        train = np.setdiff1d(order, test)
        for li in range(Y.shape[1]):
            b, a = fit_loglinear(P[train], Y[train, li], ridge)
            pred[test, li] = np.exp(b + P[test] @ a)
    out = {}
    for li, L in enumerate(LANGS):
        r = np.corrcoef(pred[:, li], Y[:, li])[0, 1]
        rmse = float(np.sqrt(np.mean((pred[:, li] - Y[:, li]) ** 2)))
        out[L] = {"pearson_r": float(r), "rmse": rmse}
    return out


# --------------------------------------------------------------------------
# solve
# --------------------------------------------------------------------------

def hull_bounds(P, groups, slack=1.0):
    """Per-dataset caps and per-group macro bounds from the observed swarm.

    The regression is only supported inside the region the swarm explored;
    solving outside it extrapolates a log-linear model with no error bars.
    slack > 1.0 allows a modest extension beyond the observed maximum.
    """
    caps = P.max(axis=0) * slack
    gb = {}
    for name, idxs in groups.items():
        g = P[:, list(idxs)].sum(axis=1)
        gb[name] = (float(g.min()), float(min(1.0, g.max() * slack)))
    return caps, gb


def solve(models, lang_weights, caps=None, p_nat=None, kl_lambda=0.0,
          groups=None, group_bounds=None, bpb_caps=None):
    """Minimise the weighted sum of predicted BPB. Returns the mixture."""
    if cp is None:
        raise SystemExit("cvxpy not installed:  pip install cvxpy")
    m = len(models[LANGS[0]][1])
    p = cp.Variable(m, nonneg=True)

    obj = 0
    for L in LANGS:
        b, a = models[L]
        obj = obj + lang_weights[L] * cp.exp(b + a @ p)
    if kl_lambda > 0 and p_nat is not None:
        obj = obj + kl_lambda * cp.sum(cp.kl_div(p, p_nat))

    cons = [cp.sum(p) == 1]
    if caps is not None:
        cons.append(p <= caps)
    if group_bounds and groups:
        for name, (lo, hi) in group_bounds.items():
            g = cp.sum(p[list(groups[name])])
            cons += [g >= lo, g <= hi]
    if bpb_caps:
        # No-drop: predicted BPB_L(p) <= target. Since log BPB = b + a.p, this is
        # the linear constraint a.p <= log(target) - b.
        for L, target in bpb_caps.items():
            b, a = models[L]
            cons.append(a @ p <= float(np.log(target)) - b)

    prob = cp.Problem(cp.Minimize(obj), cons)
    for name in ("CLARABEL", "ECOS", "SCS"):
        if name in cp.installed_solvers():
            prob.solve(solver=getattr(cp, name))
            break
    else:
        prob.solve()
    if p.value is None:
        raise SystemExit(f"solver failed: {prob.status}")
    w = np.maximum(p.value, 0)
    return w / w.sum()


def predict(models, p):
    return {L: float(np.exp(b + a @ p)) for L, (b, a) in models.items()}


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------

def load_swarm(path):
    """Expects {"dataset_order": [...], "runs": [{"weights_full": [...],
    "bpb": {"en": .., "fr": .., "de": ..}}, ...]}"""
    d = json.load(open(path))
    P = np.array([r["weights_full"] for r in d["runs"]], dtype=float)
    P = P / P.sum(axis=1, keepdims=True)
    Y = np.array([[r["bpb"][L] for L in LANGS] for r in d["runs"]], dtype=float)
    return d["dataset_order"], P, Y


def make_demo(m=16, K=65, seed=0):
    """Synthetic swarm so the pipeline can be tested before any runs exist."""
    rng = np.random.default_rng(seed)
    groups = {"en": range(0, 2), "fr": range(2, 9), "de": range(9, 16)}
    P = []
    for _ in range(K):
        c = math.exp(rng.uniform(math.log(0.2), math.log(4.0)))
        alpha = np.zeros(m)
        for idxs in groups.values():
            idxs = list(idxs)
            alpha[idxs] = c * 21.0 * (1 / 3) / len(idxs)
        P.append(rng.dirichlet(alpha))
    P = np.array(P)

    true_a = {}
    for li, L in enumerate(LANGS):
        a = rng.uniform(-0.05, 0.05, m)
        a[list(groups[L])] -= 0.55          # own-language data helps that language
        true_a[L] = a
    Y = np.array([[math.exp(-0.15 + true_a[L] @ p) for L in LANGS] for p in P])
    Y *= rng.normal(1.0, 0.01, Y.shape)
    return [f"ds{i:02d}" for i in range(m)], P, Y


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swarm")
    ap.add_argument("--tokens", help="json {dataset_path: token_count}")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--train-tokens", type=float, default=5e9)
    ap.add_argument("--max-epochs", type=float, default=4.0)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--kl-lambda", type=float, default=0.0)
    ap.add_argument("--hull", action="store_true",
                    help="constrain the solution to the region the swarm explored")
    ap.add_argument("--hull-slack", type=float, default=1.0,
                    help="allow this multiple of the observed maximum (default 1.0)")
    ap.add_argument("--nodrop", action="append", default=[], metavar="LANG=BPB",
                    help="cap predicted BPB for a language, e.g. --nodrop en=1.1334. "
                         "Repeatable. Use measured baselines, not predicted ones.")
    ap.add_argument("--kl-prior", choices=["centroid", "natural"],
                    default="centroid",
                    help="reference for the KL term. 'centroid' keeps it inside "
                         "the sampled region; 'natural' requires --tokens and "
                         "will fight --hull if the pool is skewed.")
    ap.add_argument("--out", default="optimal_mixture.json")
    args = ap.parse_args()

    if args.demo:
        names, P, Y = make_demo()
    elif args.swarm:
        names, P, Y = load_swarm(args.swarm)
    else:
        raise SystemExit("pass --swarm or --demo")

    print(f"swarm: {P.shape[0]} runs, {P.shape[1]} datasets\n")

    cv = cross_validate(P, Y, ridge=args.ridge)
    print("cross-validated fit (5-fold, held-out):")
    for L in LANGS:
        print(f"  {L}   pearson r = {cv[L]['pearson_r']:.3f}   rmse = {cv[L]['rmse']:.4f}")
    if min(cv[L]["pearson_r"] for L in LANGS) < 0.8:
        print("\n  WARNING: fit is weak. The proposed mixture is not trustworthy.")
        print("  Consider more swarm runs or a different regression family.")

    models = {L: fit_loglinear(P, Y[:, li], args.ridge) for li, L in enumerate(LANGS)}

    groups = {"en": range(0, 2), "fr": range(2, 9), "de": range(9, 16)}
    caps = None
    gb = None
    if args.hull:
        caps, gb = hull_bounds(P, groups, args.hull_slack)
        print(f"\nhull constraints (slack {args.hull_slack:g}):")
        print(f"  per-dataset caps: {100*caps.min():.1f}% - {100*caps.max():.1f}%")
        for L in LANGS:
            print(f"  macro {L}: {100*gb[L][0]:.1f}% - {100*gb[L][1]:.1f}%")

    if args.tokens:
        tok = json.load(open(args.tokens))
        N = np.array([tok[n] for n in names], dtype=float)
        rep = np.minimum(args.max_epochs * N / args.train_tokens, 1.0)
        caps = rep if caps is None else np.minimum(caps, rep)
        print(f"\nrepetition caps at {args.max_epochs:g} epochs "
              f"over {args.train_tokens:.2g} tokens: "
              f"min {caps.min():.3f}, max {caps.max():.3f}")
        if caps.sum() < 1.0:
            raise SystemExit("caps infeasible: not enough tokens for one epoch-limited pass")

    # Two distinct quantities that must never be conflated.
    #
    #   p_prior   the reference the KL term pulls toward. The swarm centroid is
    #             the right choice: it lies inside the region the swarm sampled,
    #             so the regulariser does not fight the hull constraint.
    #   p_natural the token-proportional distribution N_j / sum(N). This is the
    #             experimental baseline and is defined only when token counts
    #             are supplied. It is never substituted by the prior.
    #
    # An earlier version used one variable for both and wrote it out as
    # "natural_mixture", which put the centroid into a field named for the
    # natural distribution and from there into a drafted chapter.
    p_prior = P.mean(axis=0)
    p_prior_source = "swarm centroid"
    p_natural = None
    if args.tokens:
        p_natural = N / N.sum()
        if args.kl_prior == "natural":
            p_prior = p_natural
            p_prior_source = "token-proportional"

    bpb_caps = {}
    for item in args.nodrop:
        L, v = item.split("=")
        if L not in LANGS:
            raise SystemExit(f"unknown language in --nodrop: {L}")
        bpb_caps[L] = float(v)
    if bpb_caps:
        print("\nno-drop caps on predicted BPB:")
        for L, v in bpb_caps.items():
            print(f"  {L} <= {v:.4f}")

    equal = {L: 1 / 3 for L in LANGS}
    try:
        p_opt = solve(models, equal, caps, p_prior, args.kl_lambda, groups, gb,
                      bpb_caps)
    except SystemExit as e:
        if bpb_caps:
            print(f"\nINFEASIBLE with the no-drop caps: {e}")
            print("No mixture in the explored region satisfies them. That is itself")
            print("a result: the trade-off is unavoidable within the swarm's coverage.")
            raise
        raise

    print("\noptimal mixture (equal language weights):")
    for n, w in sorted(zip(names, p_opt), key=lambda t: -t[1]):
        print(f"  {w * 100:6.2f}%  {n}")

    print(f"\nKL prior: {p_prior_source}")
    print("\nmacro shares:")
    for L, idxs in groups.items():
        nat = (f"  (natural {100 * p_natural[list(idxs)].sum():5.1f}%)"
               if p_natural is not None else "")
        print(f"  {L}  {100 * p_opt[list(idxs)].sum():5.1f}%{nat}")

    po = predict(models, p_opt)
    pn = predict(models, p_natural) if p_natural is not None else None
    print("\npredicted bpb:")
    for L in LANGS:
        if pn is None:
            print(f"  {L}   optimal {po[L]:.4f}")
        else:
            print(f"  {L}   optimal {po[L]:.4f}   natural {pn[L]:.4f}   "
                  f"delta {100 * (po[L] - pn[L]) / pn[L]:+.1f}%")
    if pn is None:
        print("  (no --tokens: the natural distribution is undefined and is "
              "not reported)")

    print("\nlanguage-weight sweep (english weight -> macro shares):")
    sweep = []
    for we in [0.0, 0.2, 1 / 3, 0.5, 0.7, 1.0]:
        rest = (1 - we) / 2
        pw = solve(models, {"en": we, "fr": rest, "de": rest}, caps, p_prior,
                   args.kl_lambda, groups, gb, bpb_caps)
        row = {L: float(pw[list(idxs)].sum()) for L, idxs in groups.items()}
        row["w_en"] = we
        row["mixture"] = pw.tolist()
        sweep.append(row)
        print(f"  w_en={we:.2f}  ->  en {100*row['en']:5.1f}%  "
              f"fr {100*row['fr']:5.1f}%  de {100*row['de']:5.1f}%")

    out = {
        "dataset_order": names,
        "cross_validation": cv,
        "optimal_mixture": p_opt.tolist(),
        "predicted_bpb_optimal": po,
        "kl_prior": p_prior.tolist(),
        "kl_prior_source": p_prior_source,
        "language_weight_sweep": sweep,
    }
    # Written only when token counts define it. Absent is correct; a
    # substitute would be a mislabelled field.
    if p_natural is not None:
        out["natural_mixture"] = p_natural.tolist()
        out["predicted_bpb_natural"] = pn
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
