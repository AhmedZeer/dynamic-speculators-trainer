"""Merge generate_long.py parts into the long sweep's selection.json (CPU).

heldout      16 finished responses >= 8,192 tokens per family (sweep rows)
calibration  2 finished responses >= 6,144 tokens per family, disjoint
train        every other finished response (static-long LoRA)

Responses that hit the 30K cap are reported but not used: capped thinking
traces often end in repetition loops.

Usage: python scripts/headroom/select_long.py PART.jsonl [...] --out selection.json
"""

import argparse
import json
import random
import statistics
from pathlib import Path

FAMILIES = ("math", "code", "stem")


def summary(rows):
    out = {}
    for family in FAMILIES:
        lengths = sorted(r["response_length"] for r in rows if r["family"] == family)
        capped = sum(r["finish_reason"] != "stop" for r in rows if r["family"] == family)
        if lengths:
            out[family] = {
                "rows": len(lengths), "capped": capped,
                "median": statistics.median(lengths),
                "p25": lengths[len(lengths) // 4], "p75": lengths[3 * len(lengths) // 4],
                "max": lengths[-1],
                ">=8K": sum(n >= 8192 for n in lengths),  # noqa: PLR2004
                ">=12.8K": sum(n >= 12800 for n in lengths),  # noqa: PLR2004
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout", type=int, default=16)
    parser.add_argument("--heldout-min", type=int, default=8192)
    parser.add_argument("--calibration", type=int, default=2)
    parser.add_argument("--calibration-min", type=int, default=6144)
    args = parser.parse_args()
    rows = []
    for part in args.parts:
        for line in part.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    for r in rows:
        r["key"] = f"long-{r['family']}/{r['uuid']}"
        r["domain"] = r["family"]
    stats = summary(rows)
    heldout, calibration = [], []
    for family in FAMILIES:
        done = sorted((r for r in rows if r["family"] == family
                       and r["finish_reason"] == "stop"), key=lambda r: r["key"])
        rng = random.Random(f"long/{family}")
        pool = [r for r in done if r["response_length"] >= args.heldout_min]
        take = rng.sample(pool, min(args.heldout, len(pool)))
        heldout += sorted(take, key=lambda r: r["key"])
        rest = [r for r in done if r not in take
                and r["response_length"] >= args.calibration_min]
        calibration += rng.sample(rest, min(args.calibration, len(rest)))
        stats[family]["heldout"] = len(take)
    used = {r["key"] for r in heldout + calibration}
    train = [r for r in rows if r["finish_reason"] == "stop" and r["key"] not in used]
    stats["train_rows"] = len(train)
    stats["train_response_tokens"] = sum(r["response_length"] for r in train)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"stats": stats, "heldout": heldout,
                                    "calibration": calibration, "train": train}))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
