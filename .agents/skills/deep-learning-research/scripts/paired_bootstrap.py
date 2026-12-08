#!/usr/bin/env python3
"""Paired, group-aware bootstrap interval for the difference between two systems (B - A).

The resampling unit is the independent group (speaker, patient, source video, document...).
All items of a sampled group stay together, so correlated items (crops, frames, utterances of
one speaker) do not inflate certainty. Without --group-col every item is its own group.

Metric forms
  mean  (default)  metric = mean of per-item values, e.g. per-case Dice or 0/1 correctness.
                   --weighting item  : pooled mean over all items in the resample (default)
                   --weighting group : mean of per-group means (each group counts equally)
  ratio            give denominator column(s); metric = sum(numerator) / sum(denominator),
                   e.g. corpus WER = sum(word errors) / sum(reference words).
                   Do not average per-utterance WER; that is a different estimand.

Inputs (choose one)
  1) One CSV holding both systems, one row per item:
       --csv per_item.csv --a-col base_err --b-col new_err
       [--a-den-col ref_words --b-den-col ref_words] [--group-col speaker] [--id-col utt_id]
  2) Two per-system CSVs joined on an item id (ID sets must match exactly):
       --a-csv base.csv --b-csv new.csv --id-col utt_id --value-col errors
       [--den-col ref_words] [--group-col speaker]

Output: metric for A and B on the full data, B - A, the improvement in the metric's good
direction, a percentile interval, the share of replicates in which B is better, counts and
warnings. No p-value is produced on purpose: report the effect and its interval.

Requires numpy. Example:
  python paired_bootstrap.py --csv wer_items.csv --a-col base_err --b-col new_err \
      --a-den-col words --b-den-col words --group-col speaker --json out.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np


def _float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return rows, reader.fieldnames or []


def _require(cols, fieldnames, path):
    missing = [c for c in cols if c and c not in fieldnames]
    if missing:
        sys.exit(f"error: {path} lacks column(s) {missing}; available: {fieldnames}")


def load_single(args):
    rows, fields = _read_csv(args.csv)
    need = [args.a_col, args.b_col, args.a_den_col, args.b_den_col, args.group_col, args.id_col]
    _require(need, fields, args.csv)
    if bool(args.a_den_col) != bool(args.b_den_col):
        sys.exit("error: give both --a-den-col and --b-den-col, or neither")
    items = []
    for i, r in enumerate(rows):
        items.append({
            "id": r[args.id_col] if args.id_col else str(i),
            "group": r[args.group_col] if args.group_col else None,
            "a": _float(r[args.a_col]),
            "b": _float(r[args.b_col]),
            "a_den": _float(r[args.a_den_col]) if args.a_den_col else 1.0,
            "b_den": _float(r[args.b_den_col]) if args.b_den_col else 1.0,
        })
    if args.id_col:
        ids = [it["id"] for it in items]
        if len(set(ids)) != len(ids):
            sys.exit(f"error: duplicate values in --id-col {args.id_col}")
    return items, bool(args.a_den_col)


def load_pair(args):
    if not args.id_col or not args.value_col:
        sys.exit("error: two-file mode needs --id-col and --value-col")
    rows_a, fa = _read_csv(args.a_csv)
    rows_b, fb = _read_csv(args.b_csv)
    _require([args.id_col, args.value_col, args.den_col, args.group_col], fa, args.a_csv)
    _require([args.id_col, args.value_col, args.den_col], fb, args.b_csv)

    def index(rows, path):
        out = {}
        for r in rows:
            k = r[args.id_col]
            if k in out:
                sys.exit(f"error: duplicate id {k!r} in {path}")
            out[k] = r
        return out

    ia, ib = index(rows_a, args.a_csv), index(rows_b, args.b_csv)
    only_a, only_b = set(ia) - set(ib), set(ib) - set(ia)
    if only_a or only_b:
        sys.exit(
            f"error: item ids differ ({len(only_a)} only in A, {len(only_b)} only in B), e.g. "
            f"{sorted(only_a)[:3]} / {sorted(only_b)[:3]}. A paired comparison needs the same items."
        )
    check_group = args.group_col and args.group_col in fb
    items = []
    for k in ia:
        ra, rb = ia[k], ib[k]
        if check_group and ra[args.group_col] != rb[args.group_col]:
            sys.exit(f"error: item {k!r} has group {ra[args.group_col]!r} in A but {rb[args.group_col]!r} in B")
        items.append({
            "id": k,
            "group": ra[args.group_col] if args.group_col else None,
            "a": _float(ra[args.value_col]),
            "b": _float(rb[args.value_col]),
            "a_den": _float(ra[args.den_col]) if args.den_col else 1.0,
            "b_den": _float(rb[args.den_col]) if args.den_col else 1.0,
        })
    return items, bool(args.den_col)


def aggregate(items, ratio, weighting):
    """Return per-group numerator/denominator arrays for A and B."""
    groups = {}
    for it in items:
        g = it["group"] if it["group"] is not None else ("__item__", it["id"])
        groups.setdefault(g, []).append(it)
    keys = list(groups)
    na, da, nb, db = (np.zeros(len(keys)) for _ in range(4))
    sizes = np.zeros(len(keys), dtype=int)
    for j, g in enumerate(keys):
        its = groups[g]
        sizes[j] = len(its)
        a = np.array([x["a"] for x in its])
        b = np.array([x["b"] for x in its])
        if ratio:
            na[j], nb[j] = a.sum(), b.sum()
            da[j] = sum(x["a_den"] for x in its)
            db[j] = sum(x["b_den"] for x in its)
        elif weighting == "group":
            na[j], nb[j], da[j], db[j] = a.mean(), b.mean(), 1.0, 1.0
        else:
            na[j], nb[j], da[j], db[j] = a.sum(), b.sum(), len(its), len(its)
    return na, da, nb, db, sizes


def bootstrap(na, da, nb, db, n_boot, seed, chunk_cells=20_000_000):
    rng = np.random.default_rng(seed)
    g = len(na)
    p = np.full(g, 1.0 / g)
    chunk = max(1, min(n_boot, chunk_cells // g))
    out_a, out_b = [], []
    done = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        while done < n_boot:
            k = min(chunk, n_boot - done)
            w = rng.multinomial(g, p, size=k).astype(float)  # group multiplicities per replicate
            out_a.append((w @ na) / (w @ da))
            out_b.append((w @ nb) / (w @ db))
            done += k
    return np.concatenate(out_a), np.concatenate(out_b)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    ap.add_argument("--a-col")
    ap.add_argument("--b-col")
    ap.add_argument("--a-den-col")
    ap.add_argument("--b-den-col")
    ap.add_argument("--a-csv")
    ap.add_argument("--b-csv")
    ap.add_argument("--value-col")
    ap.add_argument("--den-col")
    ap.add_argument("--id-col")
    ap.add_argument("--group-col")
    ap.add_argument("--weighting", choices=["item", "group"], default="item")
    ap.add_argument("--higher-is-better", action="store_true", help="set for Dice, accuracy, F1...; omit for WER, error, loss")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-missing", action="store_true", help="explicitly permit paired exclusion of nonfinite rows; report count")
    ap.add_argument("--json", help="write results to this JSON file")
    args = ap.parse_args(argv)

    if args.n_boot <= 0 or not 0 < args.alpha < 1 or args.seed < 0:
        ap.error("--n-boot must be positive, --alpha in (0,1), --seed nonnegative")
    if args.csv and (args.a_csv or args.b_csv):
        sys.exit("error: use either --csv or --a-csv/--b-csv, not both")
    if args.csv:
        if not (args.a_col and args.b_col):
            sys.exit("error: --csv needs --a-col and --b-col")
        items, ratio = load_single(args)
    elif args.a_csv and args.b_csv:
        items, ratio = load_pair(args)
    else:
        sys.exit("error: give --csv, or both --a-csv and --b-csv")
    if ratio and args.weighting == "group":
        sys.exit("error: --weighting group applies to mean metrics only; ratio metrics pool numerators and denominators")

    warnings = []
    if any(not str(it["id"] or "").strip() for it in items):
        sys.exit("error: blank item ID")
    if args.group_col and any(not str(it["group"] or "").strip() for it in items):
        sys.exit("error: blank group ID")
    n_total = len(items)
    items = [it for it in items if all(math.isfinite(it[k]) for k in ("a", "b", "a_den", "b_den"))]
    if len(items) < n_total:
        if not args.drop_missing:
            sys.exit("error: nonfinite or missing values; audit exclusions or explicitly use --drop-missing")
        warnings.append(f"dropped {n_total - len(items)} item(s) with missing/non-numeric values (dropped from both systems)")
    if not items:
        sys.exit("error: no usable items")

    if ratio and any(it["a_den"] < 0 or it["b_den"] < 0 for it in items):
        sys.exit("error: negative ratio denominator")
    na, da, nb, db, sizes = aggregate(items, ratio, args.weighting)
    n_groups = len(na)
    if n_groups < 2:
        sys.exit("error: need at least 2 independent groups to bootstrap")
    if da.sum() <= 0 or db.sum() <= 0:
        sys.exit("error: denominators sum to zero")

    a_hat, b_hat = na.sum() / da.sum(), nb.sum() / db.sum()
    diff_hat = b_hat - a_hat
    sign = 1.0 if args.higher_is_better else -1.0

    a_star, b_star = bootstrap(na, da, nb, db, args.n_boot, args.seed)
    d_star = b_star - a_star
    ok = np.isfinite(d_star)
    if (~ok).any():
        warnings.append(f"{int((~ok).sum())} replicate(s) had a zero denominator and were discarded")
    d_star = d_star[ok]
    if not d_star.size:
        sys.exit("error: no finite bootstrap replicates; inspect denominators and group structure")
    if d_star.size < 0.95 * args.n_boot:
        warnings.append("more than 5% of replicates invalid; interval is conditional on valid replicates and may be unreliable")
    lo, hi = np.quantile(d_star, [args.alpha / 2, 1 - args.alpha / 2])
    better = float(np.mean(sign * d_star > 0))

    if n_groups < 10:
        warnings.append(f"only {n_groups} independent groups: treat the interval as descriptive, report per-group results")
    if lo <= 0 <= hi:
        warnings.append("interval includes 0: the data are compatible with no difference (this is not proof of equivalence)")
    if args.group_col is None:
        warnings.append("no --group-col: items treated as independent; confirm that no speaker/patient/source appears more than once")

    imp_lo, imp_hi = sorted((sign * lo, sign * hi))
    res = {
        "metric_form": "ratio" if ratio else f"mean ({args.weighting}-weighted)",
        "direction": "higher is better" if args.higher_is_better else "lower is better",
        "n_items": len(items),
        "n_items_excluded": n_total - len(items),
        "n_boot_requested": args.n_boot,
        "n_groups": n_groups,
        "items_per_group_min_median_max": [int(sizes.min()), float(np.median(sizes)), int(sizes.max())],
        "A": a_hat,
        "B": b_hat,
        "diff_B_minus_A": diff_hat,
        "diff_ci": [float(lo), float(hi)],
        "improvement": sign * diff_hat,
        "improvement_ci": [float(imp_lo), float(imp_hi)],
        "relative_improvement_pct": (100.0 * sign * diff_hat / abs(a_hat)) if a_hat != 0 else None,
        "share_replicates_B_better": better,
        "confidence": 1 - args.alpha,
        "n_boot_used": int(d_star.size),
        "seed": args.seed,
        "warnings": warnings,
    }

    pct = int(round(100 * (1 - args.alpha)))
    print(f"metric: {res['metric_form']}, {res['direction']}")
    print(f"items: {res['n_items']}   independent groups: {n_groups}   items/group min/median/max: {res['items_per_group_min_median_max']}")
    print(f"A = {a_hat:.6g}   B = {b_hat:.6g}")
    print(f"B - A = {diff_hat:.6g}   {pct}% CI [{lo:.6g}, {hi:.6g}]")
    print(f"improvement (good direction) = {sign * diff_hat:.6g}   {pct}% CI [{imp_lo:.6g}, {imp_hi:.6g}]")
    if res["relative_improvement_pct"] is not None:
        print(f"relative improvement vs A = {res['relative_improvement_pct']:.3g}%")
    print(f"share of replicates where B is better: {better:.3f}")
    for w in warnings:
        print(f"warning: {w}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    main()
