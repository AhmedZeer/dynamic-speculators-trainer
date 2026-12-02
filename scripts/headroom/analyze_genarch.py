"""Compare generator-architecture runs (gB, gM1..gM4) against round-1 references.

Paired tau differences (95% bootstrap over rows) against the round-1 static,
domain and refresh-dyn16 generators, plus the probe: condition effective rank,
leave-one-out domain probe accuracy, and own adapter minus its domain-mean
adapter at t=0.

Usage: python scripts/headroom/analyze_genarch.py RUN_DIR [RUN_DIR ...]
Each RUN_DIR holds prompt.json and prompt.{records,probe}.jsonl (plain or .gz).
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path


def read_lines(path):
    """Lines of ``path`` or of ``path``.gz."""
    if path.exists():
        return path.read_text().splitlines()
    with gzip.open(path.with_name(path.name + ".gz"), "rt") as f:
        return f.read().splitlines()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import bootstrap, tau  # noqa: E402

REF = (Path(__file__).resolve().parents[2]
       / "docs/experiments/results/benchmarks/2026-11-30-headroom")
table = defaultdict(dict)  # (set, window, t) -> adapter -> key -> tau


def load(lines):
    for line in lines:
        if line.strip():
            r = json.loads(line)
            table[(r.get("set"), r["window"], r["t"])].setdefault(r["adapter"], {})[r["key"]] = tau(r)


for name in ("o1_records.jsonl.gz", "refresh_dyn16_records.jsonl.gz"):
    with gzip.open(REF / name, "rt") as f:
        load(f)
runs = []
probes = {}
for d in map(Path, sys.argv[1:]):
    load(read_lines(d / "prompt.records.jsonl"))
    meta = json.loads((d / "prompt.json").read_text())
    runs.append(meta["label"])
    own, mean = {}, {}
    for line in read_lines(d / "prompt.probe.jsonl"):
        r = json.loads(line)
        (mean if r["adapter"].endswith("_dommean") else own)[r["key"]] = tau(r)
    keys = sorted(set(own) & set(mean))
    probes[meta["label"]] = (meta.get("probe"), bootstrap([own[k] - mean[k] for k in keys]), len(keys))


def fmt(ci):
    return f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"


refs = ["static", "domain", "gen_prompt_dyn16", "gen_null_dyn16"]
for run in runs:
    p, own_vs_mean, n = probes[run]
    print(f"\n## {run}")
    if p:
        print(f"probe: condition eff. rank {p['condition_effective_rank']:.1f}/{p['condition_dim']}, "
              f"domain probe acc {p['domain_probe_accuracy']:.3f} (chance {p['chance']:.3f}); "
              f"own - domain-mean adapter (t=0, n={n}): {fmt(own_vs_mean)}")
    print("| set | window | t | n | " + " | ".join(f"vs {r}" for r in refs) + " |")
    print("|---|---|---|---|" + "---|" * len(refs))
    for (s, w, t), ads in sorted(table.items(), key=lambda x: (str(x[0][0]), x[0][1], x[0][2])):
        if run not in ads or w != "score":
            continue
        cells = []
        for ref in refs:
            other = ads.get(ref, {})
            ks = [k for k in ads[run] if k in other]
            cells.append(fmt(bootstrap([ads[run][k] - other[k] for k in ks])) if ks else "-")
        print(f"| {s} | {w} | {t} | {len(ads[run])} | " + " | ".join(cells) + " |")
