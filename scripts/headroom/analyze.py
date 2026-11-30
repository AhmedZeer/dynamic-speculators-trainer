"""Summarize O1 headroom records and O2-O4 capacity results.

Usage: python scripts/headroom/analyze.py HEADROOM_DIR [--out DIR]

O1: for every (set, domain group, cut t, adapter, window) the mean over rows of
the per-row tau (expected accepted length incl. bonus token, teacher-forced,
on that window) and the paired per-row difference to the static and the
domain LoRA, with 95% bootstrap intervals over rows (prompt resampling only;
one fit per row, no repeated-trial variance).
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DEPTHS = 3


def tau(c):
    return 1.0 + sum(c[f"full_acc_{d}_sum"] / max(c[f"full_acc_{d}_total"], 1.0)
                     for d in range(DEPTHS))


def bootstrap(values, reps=2000, seed=0):
    if not values:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(reps))
    return sum(values) / n, means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def load_o1(path):
    table = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            table[(r["set"], r["domain"], r["key"], r["t"], r["adapter"],
                   r["window"])] = tau(r)
    return table


def o1_summary(table):
    groups = defaultdict(lambda: defaultdict(dict))
    for (set_, domain, key, t, adapter, window), value in table.items():
        for group in (f"{set_}/{domain}", f"{set_}/all"):
            groups[(group, t, window)][adapter][key] = value
    rows = []
    for (group, t, window), adapters in sorted(groups.items()):
        static, domain = adapters.get("static", {}), adapters.get("domain", {})
        for adapter, values in sorted(adapters.items()):
            keys = sorted(values)
            entry = {"group": group, "t": t, "window": window, "adapter": adapter,
                     "rows": len(keys), "tau": bootstrap([values[k] for k in keys])}
            for name, ref in (("vs_static", static), ("vs_domain", domain)):
                paired = [values[k] - ref[k] for k in keys if k in ref]
                entry[name] = bootstrap(paired)
            rows.append(entry)
    return rows


def fmt(ci):
    mean, lo, hi = ci
    return f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def o1_markdown(rows):
    lines = ["| group | t | window | adapter | rows | tau | vs static | vs domain |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['group']} | {r['t']} | {r['window']} | {r['adapter']} | "
                     f"{r['rows']} | {r['tau'][0]:.3f} | {fmt(r['vs_static'])} | "
                     f"{fmt(r['vs_domain'])} |")
    return "\n".join(lines)


def capacity_markdown(root):
    lines = ["| N | kind | updates | lr | tau start | tau end | gain | final loss |",
             "|---|---|---|---|---|---|---|---|"]
    out = []
    for path in sorted(Path(root).glob("n*-*.json")):
        d = json.loads(path.read_text())
        lines.append(f"| {d['n']} | {d['kind']} | {d['updates']} | {d['lr']:g} | "
                     f"{d['start_tau']:.3f} | {d['tau']:.3f} | "
                     f"{d['tau'] - d['start_tau']:+.3f} | {d['history'][-1]:.4f} |")
        out.append({k: d[k] for k in ("n", "kind", "updates", "lr", "start_tau",
                                      "tau")} | {"final_loss": d["history"][-1]})
    return "\n".join(lines), out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    records = args.root / "o1" / "records.jsonl"
    if records.exists():
        table = load_o1(records)
        for extra in sorted((args.root / "refresh").glob("*.records.jsonl")):
            table.update(load_o1(extra))
        rows = o1_summary(table)
        (out / "o1_summary.json").write_text(json.dumps(rows, indent=1))
        (out / "o1_summary.md").write_text(o1_markdown(rows) + "\n")
        print(o1_markdown([r for r in rows if r["group"].endswith("/all")
                           and r["window"] == "score"]))
    if (args.root / "capacity").exists():
        text, data = capacity_markdown(args.root / "capacity")
        (out / "capacity_summary.md").write_text(text + "\n")
        (out / "capacity_summary.json").write_text(json.dumps(data, indent=1))
        print(text)


if __name__ == "__main__":
    main()
