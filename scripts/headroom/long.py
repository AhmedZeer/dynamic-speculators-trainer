"""Long-horizon headroom sweep ("Next: two GPU hours", steps 2-3 of the plan).

Rows come from scripts/headroom/generate_long.py (Qwen3-8B, thinking on, 30K
cap), merged into ``--out/selection.json`` with three disjoint groups:

  train        static-long LoRA training rows (step 2)
  heldout      sweep rows, >= 8K finished responses, 16 per family (step 3)
  calibration  TTS-style learning-rate / steps-per-chunk grid (never reported)

Stages (all outputs node-local under ``--out``; nothing large goes to Drive):

  static_long  R01 continued ~300 updates on the train rows (truncated to the
               extractor context), same recipe as the domain LoRAs
  calib        TTS-style grid on the calibration rows
  sweep        one or more ``ADAPTERS@ROWS`` specs, e.g.
               "base,static,prefix_full,tts_full@0/3" (rows i mod n) or "@all"

Round 2 (larger set, see select_long.py): ``static`` trains named variants
(``--static-spec name:rows:response_cap:seed:updates``, rows = first | all),
``calib --tts-start NAME`` calibrates TTS-style from a variant, ``gens`` trains
refresh generators on the long training rows on top of a frozen variant, and
``short`` scores variants on the first pass's short (thinking-off) O1 rows.
Sweep adapter names: base, static, static:NAME, prefix_full~NAME,
tts_full~NAME (``~`` = start adapter, R01 if absent), gen:ARM, domain.

Adapters: base (B = 0), static (R01), static_long, domain (O1a LoRA of the
row's family), gen_prompt / gen_prefix (refresh dyn16 generators, read-only),
prefix_full (full LoRA fitted on [0, t)), tts_full (online, one adapter per
response, ``steps`` updates per chunk). Every adapter is scored teacher-forced
on [t, t + 512) for t in CUTS that fit the (truncated) response.
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as base  # noqa: E402

from speculators.bank.artifacts import write_json  # noqa: E402
from speculators.generator import headroom as hr  # noqa: E402

WINDOW, CHUNK = 512, 256
CUTS = (0, 1024, 2048, 4096, 8192, 12288)
SWEEP_RESPONSE = CUTS[-1] + WINDOW  # response tokens kept for sweep rows
CALIB_RESPONSE = 6144
PREFIX_LR, PREFIX_STEPS = 1e-4, 20  # O1 calibration choice for prefix_full
TTS_GRID = {"lr": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3], "steps": [1, 3]}
FAMILY_DOMAIN = {"math": "math", "code": "code", "stem": "stem"}


def truncate(row, total):
    end = min(len(row["input_ids"]), total)
    return {**row, "input_ids": row["input_ids"][:end],
            "loss_mask": row["loss_mask"][:end]}


def sweep_row(row, cap=SWEEP_RESPONSE):
    out = truncate(row, row["prompt_length"] + cap)
    out["cuts"] = hr.cuts_for(hr.response_length(out), CUTS, WINDOW)
    return out


def pick(rows, spec):
    if spec == "all":
        return rows
    keep = set()
    for part in spec.split(","):
        i, n = map(int, part.split("/"))
        keep |= {j for j in range(len(rows)) if j % n == i}
    return [r for j, r in enumerate(rows) if j in keep]


# ------------------------------------------------------------------- stages


def stage_static_long(args, ctx):
    target = args.out / "static_long.pt"
    if target.exists():
        return
    rows = {r["key"]: truncate(r, args.max_model_len - 1)
            for r in ctx["selection"]["train"]}
    states = hr.StreamingStates(ctx["extractor"], rows, capacity_gib=args.ram_gib)
    started = time.perf_counter()
    factors, history = hr.train_static(
        ctx["drafter"], states, rows, sorted(rows), ctx["static"],
        updates=args.static_updates, lr=1e-4, seed=42, budget=args.max_model_len,
        cohort_high=2, log=base.log)
    states.close()
    base.save_factors(target, factors, updates=args.static_updates, lr=1e-4,
                      warmup=20, cohorts="1-2 rows, 4 per update",
                      start=f"{base.R01_REPO}/{base.R01_STEP}", history=history,
                      rows=sorted(rows), seconds=time.perf_counter() - started)
    base.log(f"static_long: saved; final loss {history[-1]:.4f}")


def start_factors(args, ctx, name):
    """R01 (``static``/empty) or a trained variant out/static_NAME.pt."""
    if name in ("", "static", "r01"):
        return ctx["static"]
    cache = ctx.setdefault("variants", {})
    if name not in cache:
        cache[name] = base.load_factors(args.out / f"static_{name}.pt", "cuda")
    return cache[name]


def short_mix_rows(count, seed):
    """``count`` finished rows of R01's own training data (release subset 0),
    balanced over domains; these are the short responses R01 was trained on."""
    import random  # noqa: PLC0415

    rows = hr.load_release_rows(base.DATA_REPO, base.DATA_RELEASE, base.DATA_REVISION,
                                subsets=range(1), splits=("train",))
    out = []
    for domain in hr.DOMAINS:
        pool = sorted((r for r in rows if r["domain"] == domain
                       and r["finish_reason"] == "stop"), key=lambda r: r["key"])
        out += random.Random(f"mix/{seed}/{domain}").sample(
            pool, min(len(pool), count // len(hr.DOMAINS)))
    return out


def stage_static(args, ctx):
    """Static LoRA variants: name:rows:response_cap:seed:updates[:start[:mix]].

    ``start`` is a trained variant name (empty or absent: R01); ``mix`` adds that
    many short rows of R01's own training data to the long training rows."""
    for spec in args.static_spec.split(","):
        name, which, cap, seed, updates, *extra = spec.split(":")
        start_name = extra[0] if extra else ""
        mix = int(extra[1]) if len(extra) > 1 and extra[1] else 0
        target = args.out / f"static_{name}.pt"
        if target.exists():
            continue
        cap, seed, updates = int(cap), int(seed), int(updates)
        pool = [r for r in ctx["selection"]["train"]
                if which == "all" or r.get("batch") == which]
        rows = {r["key"]: truncate(r, min(args.max_model_len - 1,
                                          r["prompt_length"] + cap)) for r in pool}
        short_keys = []
        if mix:
            short = short_mix_rows(mix, seed)
            short_keys = sorted(r["key"] for r in short)
            rows.update({r["key"]: truncate(r, args.max_model_len - 1) for r in short})
        states = hr.StreamingStates(ctx["extractor"], rows, capacity_gib=args.ram_gib)
        started = time.perf_counter()
        factors, history = hr.train_static(
            ctx["drafter"], states, rows, sorted(rows),
            start_factors(args, ctx, start_name),
            updates=updates, lr=1e-4, seed=seed, budget=args.max_model_len,
            cohort_high=2, log=base.log)
        states.close()
        base.save_factors(target, factors, updates=updates, lr=1e-4, warmup=20,
                          seed=seed, rows_from=which, response_cap=cap,
                          cohorts="1-2 rows, 4 per update", short_mix=short_keys,
                          start=(f"static_{start_name}" if start_name else
                                 f"{base.R01_REPO}/{base.R01_STEP}"), history=history,
                          rows=sorted(rows), seconds=time.perf_counter() - started)
        base.log(f"static_{name}: {len(rows)} rows, final loss {history[-1]:.4f}")


def stage_calib(args, ctx):
    tag = f"_{args.tts_start}" if args.tts_start else ""
    target = args.out / f"tts_calibration{tag}.json"
    if target.exists():
        return
    rows = [truncate(r, r["prompt_length"] + CALIB_RESPONSE)
            for r in ctx["selection"]["calibration"]]
    store = ctx["extractor"].extract_many(rows)
    start = start_factors(args, ctx, args.tts_start)
    table, started = {}, time.perf_counter()
    for row in rows:
        payload, end = store[row["key"]], len(row["input_ids"])
        hr.add_counts(table.setdefault("static|0|0", {}), hr.score(
            ctx["drafter"], payload, row, start, end, row["prompt_length"], end))
        for lr in TTS_GRID["lr"]:
            for steps in TTS_GRID["steps"]:
                chunks = hr.sequential(ctx["drafter"], payload, row, start,
                                       "full", chunk=CHUNK, lr=lr,
                                       steps_per_chunk=steps)
                hr.add_counts(table.setdefault(f"tts|{lr}|{steps}", {}),
                              hr.window_from_chunks(chunks, 0, 10**9))
        base.log(f"calib {row['key']}: {time.perf_counter() - started:.0f}s")
    taus = {k: hr.tau(v) for k, v in table.items()}
    best = max((k for k in taus if k.startswith("tts|")), key=taus.get)
    _, lr, steps = best.split("|")
    choice = {"lr": float(lr), "steps": int(steps), "tau": taus[best],
              "static_tau": taus["static|0|0"],
              "lr_at_edge": float(lr) in (TTS_GRID["lr"][0], TTS_GRID["lr"][-1])}
    write_json(target, {"grid": TTS_GRID, "chunk": CHUNK, "table": taus,
                        "start": args.tts_start or "r01",
                        "choice": choice, "rows": [r["key"] for r in rows],
                        "response_tokens": CALIB_RESPONSE,
                        "seconds": time.perf_counter() - started})
    base.log(f"tts calibration: {choice}")


def load_generator(args, ctx, name):
    from speculators.generator.compact import CompactLoRAGenerator  # noqa: PLC0415
    from speculators.generator.config import Architecture  # noqa: PLC0415

    drafter = ctx["drafter"]
    generator = CompactLoRAGenerator(
        3 * 4096, drafter.shapes, 32,
        Architecture(kind="core", freeze_static=True, dynamic_rank=16), 8)
    generator.load_static({k: tuple(t.cpu() for t in v)
                           for k, v in ctx["static"].items()})
    saved = torch.load(args.headroom / "refresh-dyn16" / f"{name}.pt",
                       map_location="cpu", weights_only=False)
    generator.load_state_dict(saved["model"])
    if saved["progress"] < 1500:  # noqa: PLR2004 -- refresh-dyn16 trained 1,500 updates
        raise ValueError(f"{name} checkpoint is incomplete ({saved['progress']})")
    return generator.to(drafter.device).eval()


def build_generator(ctx, static, *, constant=False):
    from speculators.generator.compact import CompactLoRAGenerator  # noqa: PLC0415
    from speculators.generator.config import Architecture  # noqa: PLC0415

    drafter = ctx["drafter"]
    torch.manual_seed(42)
    generator = CompactLoRAGenerator(
        3 * 4096, drafter.shapes, 32,
        Architecture(kind="core", freeze_static=True, constant_condition=constant,
                     dynamic_rank=16), 8)
    generator.load_static({k: tuple(t.cpu() for t in v) for k, v in static.items()})
    return generator.to(drafter.device)


GEN_ARMS = {"prefix": (True, False), "prompt": (False, False), "null": (False, True)}


def stage_gens(args, ctx):
    """Refresh generators (frozen --gen-start variant + rank-16 dynamic pair)
    trained on random cuts of the long training rows."""
    static = start_factors(args, ctx, args.gen_start)
    rows = {r["key"]: truncate(r, args.max_model_len - 1)
            for r in ctx["selection"]["train"]}
    for arm in args.gen_arms.split(","):
        prefix, constant = GEN_ARMS[arm]
        final = args.out / f"gen_{arm}.json"
        if final.exists():
            continue
        generator = build_generator(ctx, static, constant=constant)
        states = hr.StreamingStates(ctx["extractor"], rows, capacity_gib=args.ram_gib)
        started = time.perf_counter()
        history = hr.train_refresh(
            ctx["drafter"], states, rows, sorted(rows), generator, prefix=prefix,
            updates=args.gen_updates, batch_size=args.gen_batch, lr=1e-4, seed=42,
            window=WINDOW, granularity=512, p_zero=0.15, log=base.log,
            checkpoint=args.out / f"gen_{arm}.pt")
        states.close()
        write_json(final, {"arm": arm, "prefix": prefix, "constant": constant,
                           "start": args.gen_start, "updates": args.gen_updates,
                           "batch_size": args.gen_batch, "lr": 1e-4, "warmup": 100,
                           "granularity": 512, "p_zero": 0.15, "dynamic_rank": 16,
                           "rows": len(rows), "history": history,
                           "seconds": time.perf_counter() - started})
        base.log(f"gen {arm}: final loss {history[-1]:.4f}")


def long_generator(args, ctx, arm):
    cache = ctx.setdefault("long_generators", {})
    if arm not in cache:
        prefix, constant = GEN_ARMS[arm]
        generator = build_generator(ctx, start_factors(args, ctx, args.gen_start),
                                    constant=constant)
        saved = torch.load(args.out / f"gen_{arm}.pt", map_location="cpu",
                           weights_only=False)
        generator.load_state_dict(saved["model"])
        cache[arm] = (generator.eval(), prefix)
    return cache[arm]


def tts_choice(args, timeout=5400, start=""):
    path = args.out / (f"tts_calibration_{start}.json" if start else
                       "tts_calibration.json")
    started = time.perf_counter()
    while not path.exists():
        if time.perf_counter() - started > timeout:
            raise TimeoutError("tts_calibration.json never arrived")
        base.log("waiting for tts_calibration.json")
        time.sleep(60)
    return json.loads(path.read_text())["choice"]


def sweep_records(args, ctx, row, payload, adapters):  # noqa: C901
    drafter, static = ctx["drafter"], ctx["static"]
    p = row["prompt_length"]
    out, timing = [], {}

    def emit(t, adapter, c):
        if c is not None:
            out.append({"key": row["key"], "domain": row["family"], "set": "L",
                        "t": t, "adapter": adapter, "window": "score", **c})

    fixed = {"base": {n: (a, torch.zeros_like(b)) for n, (a, b) in static.items()},
             "static": static, "static_long": ctx.get("static_long"),
             "domain": ctx.get("domains", {}).get(FAMILY_DOMAIN[row["family"]])}
    for name in adapters:
        started = time.perf_counter()
        family, _, start = name.partition("~")
        if name.startswith("static:"):
            f = start_factors(args, ctx, name.split(":", 1)[1])
            for t in row["cuts"]:
                emit(t, name, hr.score(drafter, payload, row, f, p + t + WINDOW, p + t,
                                       p + t + WINDOW))
        elif name.startswith("gen:"):
            generator, prefix = long_generator(args, ctx, name.split(":", 1)[1])
            with torch.no_grad():
                for t in row["cuts"]:
                    f = hr.generator_factors(generator, [hr.cut_summary(
                        payload, row, t, prefix=prefix)])
                    f = {n: tuple(v[0] for v in pair) for n, pair in f.items()}
                    emit(t, name, hr.score(drafter, payload, row, f, p + t + WINDOW,
                                           p + t, p + t + WINDOW))
        elif start and family == "prefix_full":
            origin = start_factors(args, ctx, start)
            for t in row["cuts"]:
                if t == 0:
                    continue
                adapter = hr.fit(drafter, payload, row, origin, "full", end=p + t,
                                 lo=p, hi=p + t, steps=PREFIX_STEPS, lr=PREFIX_LR)
                emit(t, name, hr.score(drafter, payload, row, adapter,
                                       p + t + WINDOW, p + t, p + t + WINDOW))
        elif start and family == "tts_full":
            start, _, setting = start.partition("~")
            if setting:  # tts_full~START~LRxSTEPS: explicit setting, no calibration
                lr, steps = setting.split("x")
                choice = {"lr": float(lr), "steps": int(steps)}
            else:
                choice = ctx.setdefault("tts_by_start", {}).get(start) or tts_choice(
                    args, start=start)
                ctx["tts_by_start"][start] = choice
            chunks = hr.sequential(drafter, payload, row, start_factors(args, ctx, start),
                                   "full", chunk=CHUNK, lr=choice["lr"],
                                   steps_per_chunk=choice["steps"])
            for t in row["cuts"]:
                emit(t, name, hr.window_from_chunks(chunks, t, t + WINDOW))
        elif name in fixed:
            for t in row["cuts"]:
                emit(t, name, hr.score(drafter, payload, row, fixed[name],
                                       p + t + WINDOW, p + t, p + t + WINDOW))
        elif name in ("gen_prompt", "gen_prefix"):
            generator = ctx["generators"][name]
            with torch.no_grad():
                for t in row["cuts"]:
                    f = hr.generator_factors(generator, [hr.cut_summary(
                        payload, row, t, prefix=name == "gen_prefix")])
                    f = {n: tuple(v[0] for v in pair) for n, pair in f.items()}
                    emit(t, f"{name}_dyn16", hr.score(drafter, payload, row, f,
                                                      p + t + WINDOW, p + t,
                                                      p + t + WINDOW))
        elif name == "prefix_full":
            for t in row["cuts"]:
                if t == 0:
                    continue
                adapter = hr.fit(drafter, payload, row, static, "full", end=p + t,
                                 lo=p, hi=p + t, steps=PREFIX_STEPS, lr=PREFIX_LR)
                emit(t, name, hr.score(drafter, payload, row, adapter,
                                       p + t + WINDOW, p + t, p + t + WINDOW))
        elif name == "tts_full":
            choice = ctx["tts"]
            chunks = hr.sequential(drafter, payload, row, static, "full", chunk=CHUNK,
                                   lr=choice["lr"], steps_per_chunk=choice["steps"])
            for t in row["cuts"]:
                emit(t, name, hr.window_from_chunks(chunks, t, t + WINDOW))
        else:
            raise ValueError(f"Unknown adapter {name}")
        timing[name] = round(time.perf_counter() - started, 1)
    return out, timing


def stage_sweep(args, ctx):
    rows = [sweep_row(r) for r in ctx["selection"]["heldout"]]
    for spec in args.sweep.split(";"):
        names, which = spec.split("@")
        adapters = names.split(",")
        if "static_long" in adapters:
            ctx["static_long"] = base.load_factors(args.out / "static_long.pt", "cuda")
        if "domain" in adapters:
            ctx["domains"] = {d: base.load_factors(args.headroom / "domain" / f"{d}.pt",
                                                   "cuda") for d in FAMILY_DOMAIN.values()}
        for name in ("gen_prompt", "gen_prefix"):
            if name in adapters:
                ctx.setdefault("generators", {})[name] = load_generator(
                    args, ctx, name.split("_")[1])
        if "tts_full" in adapters:
            ctx["tts"] = tts_choice(args)
        tag = (names.replace(",", "+").replace(":", "-").replace("~", "-from-")
               + "@" + which.replace("/", "of"))
        records = args.out / "sweep" / f"{tag}.records.jsonl"
        progress = args.out / "sweep" / f"{tag}.done.jsonl"
        records.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if progress.exists():
            done = {json.loads(x)["key"] for x in progress.read_text().splitlines() if x}
        todo = [r for r in pick(rows, which) if r["key"] not in done]
        base.log(f"sweep {tag}: {len(done)} done, {len(todo)} to go")
        for position in range(0, len(todo), 4):
            block = todo[position:position + 4]
            store = ctx["extractor"].extract_many(block)
            for row in block:
                items, timing = sweep_records(args, ctx, row, store[row["key"]], adapters)
                with records.open("a") as handle:
                    for item in items:
                        handle.write(json.dumps(item) + "\n")
                with progress.open("a") as handle:
                    handle.write(json.dumps({"key": row["key"], "seconds": timing,
                                             "cuts": row["cuts"]}) + "\n")
                base.log(f"sweep {tag} {row['key']} ({row['family']}, "
                         f"{hr.response_length(row)} tokens, cuts={row['cuts']}): {timing}")
                del store[row["key"]]


def stage_short(args, ctx):
    """Score adapters on the first pass's short thinking-off O1 rows (does a
    long-trained LoRA hurt ordinary responses?)."""
    short_args = argparse.Namespace(out=args.out / "short")
    selection = base.stage_prepare(short_args)
    names = args.short_adapters.split(",")
    target = args.out / f"short{args.short_tag}.records.jsonl"
    done = set()
    if target.exists():
        done = {json.loads(x)["key"] for x in target.read_text().splitlines() if x}
    rows = [r for r in selection["o1"] if r["key"] not in done]
    drafter = ctx["drafter"]
    for position in range(0, len(rows), 16):
        block = rows[position:position + 16]
        store = ctx["extractor"].extract_many(block)
        with target.open("a") as handle:
            for row in block:
                p = row["prompt_length"]
                for name in names:
                    f = start_factors(args, ctx, name.split(":", 1)[1]) \
                        if name.startswith("static:") else ctx["static"]
                    for t in row["cuts"]:
                        c = hr.score(drafter, store[row["key"]], row, f,
                                     p + t + base.WINDOW, p + t, p + t + base.WINDOW)
                        if c is not None:
                            handle.write(json.dumps({
                                "key": row["key"], "domain": row["domain"],
                                "set": row["set"], "t": t, "adapter": name,
                                "window": "score", **c}) + "\n")
        base.log(f"short: {position + len(block)}/{len(rows)} rows")


STAGES = {"static_long": stage_static_long, "static": stage_static,
          "calib": stage_calib, "gens": stage_gens, "sweep": stage_sweep,
          "short": stage_short}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--headroom", type=Path,
                        default=Path("/content/drive/MyDrive/dynspec-eagle3-v2/headroom"),
                        help="first-pass outputs (domain LoRAs, refresh-dyn16)")
    parser.add_argument("--local", type=Path, default=Path("/content/long-local"))
    parser.add_argument("--stages", required=True)
    parser.add_argument("--sweep", default="")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--max-model-len", type=int, default=16385)
    parser.add_argument("--static-updates", type=int, default=300)
    parser.add_argument("--ram-gib", type=float, default=50.0)
    parser.add_argument("--static-spec", default="")
    parser.add_argument("--tts-start", default="")
    parser.add_argument("--gen-start", default="big")
    parser.add_argument("--gen-arms", default="prefix,prompt,null")
    parser.add_argument("--gen-updates", type=int, default=1000)
    parser.add_argument("--gen-batch", type=int, default=8)
    parser.add_argument("--short-adapters", default="static")
    parser.add_argument("--short-tag", default="", help="short-check output file suffix")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.local.mkdir(parents=True, exist_ok=True)
    os.chdir(base.REPO)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    selection = json.loads((args.out / "selection.json").read_text())
    base.log({k: len(v) for k, v in selection.items() if isinstance(v, list)})
    target_path, drafter_path = base.models()
    with base.Extractor(args, target_path) as extractor:
        drafter = base.drafter_for(target_path, drafter_path)
        static = hr.load_static_factors(base.r01_checkpoint(args.out), drafter.paths)
        static = {n: tuple(t.to(drafter.device) for t in p) for n, p in static.items()}
        ctx = {"extractor": extractor, "drafter": drafter, "static": static,
               "selection": selection}
        for stage in args.stages.split(","):
            base.log(f"stage {stage}: start")
            STAGES[stage](args, ctx)
            base.log(f"stage {stage}: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
