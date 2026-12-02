"""Summarize the long-horizon sweep (scripts/headroom/long.py) records (CPU).

For each cut t and adapter: mean tau over held-out rows (absolute, to see
drift with position) and paired per-row differences against static R01,
static-long and the domain LoRA, with 95% bootstrap intervals over rows.
Groups: all rows, and per family.

Usage: python scripts/headroom/analyze_long.py RECORDS.jsonl [...] --out DIR
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from analyze import bootstrap, tau

REFS = ("static", "static_long", "domain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refs", default=",".join(REFS),
                        help="comma-separated reference adapters for paired differences")
    args = parser.parse_args()
    refs = args.refs.split(",")
    table = {}
    for path in args.records:
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                table[(r["domain"], r["key"], r["t"], r["adapter"])] = tau(r)
    groups = defaultdict(lambda: defaultdict(dict))
    for (family, key, t, adapter), value in table.items():
        for group in ("all", family):
            groups[(group, t)][adapter][key] = value
    rows = []
    for (group, t), adapters in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1])):
        for adapter, values in sorted(adapters.items()):
            keys = sorted(values)
            entry = {"group": group, "t": t, "adapter": adapter, "rows": len(keys),
                     "tau": bootstrap([values[k] for k in keys])}
            for ref in refs:
                other = adapters.get(ref, {})
                entry[f"vs_{ref}"] = bootstrap([values[k] - other[k] for k in keys
                                                if k in other])
            rows.append(entry)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "long_summary.json").write_text(json.dumps(rows, indent=1))

    def fmt(ci):
        return f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"

    def cell(ci):
        return fmt(ci) if ci[0] == ci[0] else "-"

    lines = ["| group | t | adapter | rows | tau | " + " | ".join(f"vs {r}" for r in refs) + " |",
             "|---|---|---|---|---|" + "---|" * len(refs)]
    lines += [f"| {r['group']} | {r['t']} | {r['adapter']} | {r['rows']} | {r['tau'][0]:.3f} | "
              + " | ".join(cell(r[f"vs_{ref}"]) for ref in refs) + " |" for r in rows]
    (args.out / "long_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(line for line in lines if "| all |" in line or line.startswith("|---")
                    or line.startswith("| group")))


if __name__ == "__main__":
    main()
