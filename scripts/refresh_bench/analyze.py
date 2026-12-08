"""Summarise the EAGLE3 refresh benchmark records (CPU only).

Reads ``<out>/eval/*.records.jsonl``, ``<out>/oracle/records.jsonl``,
``<out>/rep/{summary.json,transfer.records.jsonl}`` and ``<out>/train/*.json``
from the run's --out directory and writes ``summary.json`` and ``summary.md``.

tau = 1 + a0 + a1 + a2 from counts pooled over the scored windows (the plan's
convention); tau_readout = 1 + a0 + a0 a1 + a0 a1 a2 is logged beside it.
Paired differences resample rows (2,000 times, stratified by domain) and
compare the pooled tau of the two adapters on the same windows.

Usage: python scripts/refresh_bench/analyze.py --out RUN_DIR [--md PATH]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DEPTHS = 3
REPS = 2000


def tau(c):
    acc = [c[f"full_acc_{d}_sum"] / max(c[f"full_acc_{d}_total"], 1.0) for d in range(DEPTHS)]
    return 1.0 + sum(acc)


def tau_readout(c):
    a = [c[f"full_acc_{d}_sum"] / max(c[f"full_acc_{d}_total"], 1.0) for d in range(DEPTHS)]
    return 1.0 + a[0] + a[0] * a[1] + a[0] * a[1] * a[2]


def counts(record):
    return {k: v for k, v in record.items() if k.endswith(("_sum", "_total"))}


def add(total, other):
    for k, v in other.items():
        total[k] = total.get(k, 0.0) + v
    return total


def read(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def table(records, rename=None):
    """{adapter: {(key, t): (domain, counts)}}"""
    out = defaultdict(dict)
    for r in records:
        if r.get("window", "score") != "score":
            continue
        name = rename(r) if rename else r["adapter"]
        out[name][(r["key"], r["t"])] = (r["domain"], counts(r))
    return out


def pooled(cells, windows):
    total = {}
    for w in windows:
        add(total, cells[w][1])
    return total


KEYS = [f"full_acc_{d}_{part}" for d in range(DEPTHS) for part in ("sum", "total")]


def tau_array(x):
    """tau for count rows ``x[..., KEYS]`` (numpy)."""
    return 1.0 + sum(x[..., 2 * d] / np.maximum(x[..., 2 * d + 1], 1.0) for d in range(DEPTHS))


def paired(a, b, windows, seed=0):
    """Pooled tau(a) - tau(b) over ``windows`` with a domain-stratified row bootstrap."""
    by_row = defaultdict(list)
    for w in windows:
        by_row[w[0]].append(w)
    rows = sorted(by_row)
    if not rows:
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "rows": 0, "windows": 0}
    xa = np.array([[pooled(a, by_row[k]).get(key, 0.0) for key in KEYS] for k in rows])
    xb = np.array([[pooled(b, by_row[k]).get(key, 0.0) for key in KEYS] for k in rows])
    domain = [a[by_row[k][0]][0] for k in rows]
    strata = [np.array([i for i, d in enumerate(domain) if d == name])
              for name in sorted(set(domain))]
    point = float(tau_array(xa.sum(0)) - tau_array(xb.sum(0)))
    rng = np.random.default_rng(seed)
    weights = np.zeros((REPS, len(rows)))
    for members in strata:
        picks = rng.integers(0, len(members), size=(REPS, len(members)))
        for j in range(len(members)):
            np.add.at(weights, (np.arange(REPS), members[picks[:, j]]), 1.0)
    draws = np.sort(tau_array(weights @ xa) - tau_array(weights @ xb))
    return {"delta": point, "lo": float(draws[int(0.025 * REPS)]),
            "hi": float(draws[int(0.975 * REPS) - 1]), "rows": len(rows),
            "windows": len(windows)}


def arm_summary(arms, refs, label):
    out = {"set": label, "arms": {}}
    for name, cells in sorted(arms.items()):
        windows = sorted(cells)
        total = pooled(cells, windows)
        cuts = sorted({t for _, t in windows})
        entry = {"rows": len({k for k, _ in windows}), "windows": len(windows),
                 "tau": tau(total), "tau_readout": tau_readout(total),
                 "by_cut": {str(t): {"n": sum(1 for _, tt in windows if tt == t),
                                     "tau": tau(pooled(cells, [w for w in windows
                                                               if w[1] == t]))}
                            for t in cuts},
                 "by_domain": {}}
        for d in sorted({cells[w][0] for w in windows}):
            dw = [w for w in windows if cells[w][0] == d]
            entry["by_domain"][d] = {"n": len(dw), "tau": tau(pooled(cells, dw))}
        for ref in refs:
            if ref == name or ref not in arms:
                continue
            common = [w for w in windows if w in arms[ref]]
            entry[f"vs_{ref}"] = paired(cells, arms[ref], common)
            entry[f"vs_{ref}_by_cut"] = {
                str(t): paired(cells, arms[ref], [w for w in common if w[1] == t])
                for t in cuts if sum(1 for w in common if w[1] == t) >= 10}
        out["arms"][name] = entry
    return out


def fmt(d):
    return f"{d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="the run's --out directory")
    parser.add_argument("--md", type=Path, default=None)
    args = parser.parse_args()
    root = args.out
    summary = {"sets": {}}
    md = ["# EAGLE3 refresh benchmark: summary", ""]

    for label, path in (("long-all", root / "eval/long-all.records.jsonl"),
                        ("short-A", root / "eval/short-A.records.jsonl")):
        arms = table(read(path))
        if not arms:
            continue
        s = arm_summary(arms, ("f3", "f2"), label)
        summary["sets"][label] = s
        md += [f"## {label}", "",
               "| arm | rows | windows | tau | tau (readout) | vs F3 | vs R01 (F2) |",
               "|---|---|---|---|---|---|---|"]
        for name, e in s["arms"].items():
            md.append(f"| {name} | {e['rows']} | {e['windows']} | {e['tau']:.3f} | "
                      f"{e['tau_readout']:.3f} | {fmt(e['vs_f3']) if 'vs_f3' in e else '-'} | "
                      f"{fmt(e['vs_f2']) if 'vs_f2' in e else '-'} |")
        cuts = sorted({int(t) for e in s["arms"].values() for t in e["by_cut"]})
        md += ["", "tau by cut (windows in brackets):", "",
               "| arm | " + " | ".join(str(c) for c in cuts) + " |",
               "|---|" + "---|" * len(cuts)]
        for name, e in s["arms"].items():
            md.append(f"| {name} | " + " | ".join(
                f"{e['by_cut'][str(c)]['tau']:.3f} ({e['by_cut'][str(c)]['n']})"
                if str(c) in e["by_cut"] else "-" for c in cuts) + " |")
        md += ["", "Δτ vs F3 by cut:", "",
               "| arm | " + " | ".join(str(c) for c in cuts) + " |",
               "|---|" + "---|" * len(cuts)]
        for name, e in s["arms"].items():
            if "vs_f3_by_cut" in e:
                md.append(f"| {name} | " + " | ".join(
                    fmt(e["vs_f3_by_cut"][str(c)]) if str(c) in e["vs_f3_by_cut"] else "-"
                    for c in cuts) + " |")
        md.append("")

    # Prefix oracle against F3 on the same (row, cut) windows of the paired subset.
    oracle = table(read(root / "oracle/records.jsonl"))
    long_all = table(read(root / "eval/long-all.records.jsonl"))
    transfer = table(read(root / "rep/transfer.records.jsonl"))
    if oracle and "f3" in long_all:
        o = oracle["oracle"]
        refs = {n: long_all[n] for n in ("f3", "f2", "d4", "d16") if n in long_all}
        windows = sorted(w for w in o if all(w in r for r in refs.values()))
        arms = {"oracle": o, **refs}
        arms.update({n: c for n, c in transfer.items()})
        s = {"windows": len(windows), "rows": len({k for k, _ in windows}), "arms": {}}
        for name, cells in arms.items():
            common = [w for w in windows if w in cells]
            if not common:
                continue
            e = {"tau": tau(pooled(cells, common)), "windows": len(common)}
            if name != "f3":
                e["vs_f3"] = paired(cells, refs["f3"], common)
            s["arms"][name] = e
        o_gain = s["arms"]["oracle"]["vs_f3"]["delta"]
        for name, e in s["arms"].items():
            if name.startswith("transfer:") and o_gain:
                e["share_of_oracle_gain"] = e["vs_f3"]["delta"] / o_gain
        summary["oracle_subset"] = s
        md += ["## Paired subset: prefix oracle, routers and neighbour transfer (cuts > 0)",
               "", f"{s['rows']} rows, {s['windows']} windows; all arms on the same windows.",
               "", "| arm | tau | vs F3 | share of oracle gain |", "|---|---|---|---|"]
        for name, e in s["arms"].items():
            vs = fmt(e["vs_f3"]) if "vs_f3" in e else "-"
            share = (f"{e['share_of_oracle_gain']:.2f}" if "share_of_oracle_gain" in e
                     else "-")
            md.append(f"| {name} | {e['tau']:.3f} | {vs} | {share} |")
        md.append("")

    rep_path = root / "rep/summary.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text())
        summary["rep"] = rep
        md += ["## Representation quality (3a, long-test cuts)", "",
               "| representation | retrieval top-1 (W=512 / 1024 / 2048) | domain η² | "
               "domain acc (5-fold) | participation ratio (math/code/stem/chat) | "
               "oracle alignment (CKA) |", "|---|---|---|---|---|---|"]
        for name, r in rep["representations"].items():
            ret = " / ".join(f"{r['retrieval_pooled'].get(w, float('nan')):.3f}"
                             for w in ("512", "1024", "2048"))
            pr = " / ".join(f"{r['participation_ratio'][d]:.1f}"
                            for d in ("math", "code", "stem", "chat"))
            md.append(f"| {name} | {ret} | {r['domain_eta2']:.3f} | "
                      f"{r['domain_accuracy_5fold']:.3f} | {pr} | "
                      f"{r['oracle_alignment_cka']:.3f} |")
        md += ["", "Linear CKA between representations: " + ", ".join(
            f"{k} {v:.3f}" for k, v in rep["cka"].items()), ""]

    train = {}
    for path in sorted((root / "train").glob("*.json")):
        t = json.loads(path.read_text())
        train[t["arm"]] = {k: t.get(k) for k in ("updates", "rows", "warmup", "start",
                                                  "fallback")}
    summary["train"] = train
    if train:
        md += ["## Training", "", "| arm | updates | rows | start |", "|---|---|---|---|"]
        md += [f"| {n} | {t['updates']} | {t['rows']} | "
               f"{t.get('start') or ''}{' (falls back to ' + t['fallback'] + ')' if t.get('fallback') else ''} |"
               for n, t in train.items()]
        md.append("")

    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    text = "\n".join(md) + "\n"
    (args.md or root / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
