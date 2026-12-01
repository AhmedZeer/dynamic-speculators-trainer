"""Adapter headroom (O1) and capacity probes (O2-O4) for the R01 static LoRA.

Plan: "Beyond Domain Routing" (Arm 2). One process owns one vLLM hidden-state
extractor and runs the requested stages in order; every stage writes to
``--out`` (a Drive directory on Colab) and skips work that is already there.

  prepare    pinned rows -> selection.json (O1 sets, calibration, capacity pools)
  domain     O1a: R01 continued on one domain's subset-00000 training rows
  calibrate  lr/steps per (mode, family) on calibration rows (never reported)
  o1         O1b: base/static/domain/prefix/hindsight/TTS-style per row and cut
  capacity   O2 free codes, O3 generator, O4 shuffled control, static baseline
  refresh    generator reading prompt + response[0, t) vs prompt-only vs null,
             trained on random windows and scored on the O1 rows

Example (Colab):  python scripts/headroom/run.py --out /content/drive/.../headroom \
    --stages prepare,domain,calibrate,o1
"""

import argparse
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from train_attention_100k import stop_owned, wait_ready  # noqa: E402

from speculators.bank.artifacts import file_digest, write_json  # noqa: E402
from speculators.generator import headroom as hr  # noqa: E402

DATA_REPO = "azeeer/eagle3-qwen3-8b-trajectories-newdata-v1"
DATA_RELEASE = "r0002-24k"
DATA_REVISION = "a11c2bb00307c541d832284e330003811ea17191"  # R01's pinned revision
R01_REPO, R01_STEP = "azeeer/eagle3-nextarms-r01", "step-00001500"
R01_SHA = "e71926435e6de90c634e703ff49ffb9e051eb8874327b11e6a063e04f741290d"
TARGET, TARGET_REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
DRAFTER = "RedHatAI/Qwen3-8B-speculator.eagle3"
DRAFTER_REV = "08610ffa01dd9f16731fe8f627b85905b6aa51c4"
LAYERS = [2, 18, 33, 36]
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# O1 design (see docs/experiments/headroom/README.md for why: responses are
# short, so long cuts only exist in a long-tail set).
WINDOW, CHUNK = 512, 128
CUTS = (0, 512, 1024, 2048, 3072)
SET_A = [(d, 32, 1536) for d in hr.DOMAINS]
SET_B = [("math", 24, 3584), ("stem", 16, 3072)]
CALIBRATION = [("math", 2, 2048), ("code", 2, 2048), ("stem", 2, 2048),
               ("chat", 2, 1536)]
CAPACITY_N = 512  # balanced, subset 00001 train; N=64 is its first 16/domain


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def models():
    return (snapshot_download(TARGET, revision=TARGET_REV),
            snapshot_download(DRAFTER, revision=DRAFTER_REV))


def r01_checkpoint(out):
    path = Path(hf_hub_download(R01_REPO, f"{R01_STEP}/checkpoint.pt"))
    if file_digest(path) != R01_SHA:
        raise ValueError("R01 checkpoint checksum differs from its result.json")
    return path


# ------------------------------------------------------------------ prepare


def stage_prepare(args):
    target = args.out / "selection.json"
    if target.exists():
        return json.loads(target.read_text())
    unseen = hr.load_release_rows(DATA_REPO, DATA_RELEASE, DATA_REVISION,
                                  subsets=range(1, 6))
    set_a = hr.select_rows(unseen, SET_A, seed=0)
    set_b = hr.select_rows(unseen, SET_B, seed=1, exclude=[r["key"] for r in set_a])
    calibration = hr.select_rows(unseen, CALIBRATION, seed=2,
                                 exclude=[r["key"] for r in set_a + set_b])
    taken = {r["key"] for r in set_a + set_b + calibration}
    pool = [r for r in unseen if r["key"].startswith(tuple(
        f"{d}-00001/train/" for d in hr.DOMAINS)) and r["key"] not in taken]
    capacity = []
    for domain in hr.DOMAINS:
        rows = sorted((r for r in pool if r["domain"] == domain
                       and r["finish_reason"] == "stop"), key=lambda r: r["key"])
        capacity.extend(random.Random(f"3/{domain}").sample(rows, CAPACITY_N // 4))
    # N=64 = the first 16 of each domain; order is interleaved by domain.
    by_domain = {d: [r for r in capacity if r["domain"] == d] for d in hr.DOMAINS}
    capacity = [by_domain[d][i] for i in range(CAPACITY_N // 4) for d in hr.DOMAINS]
    selection = {
        "data": {"repo": DATA_REPO, "release": DATA_RELEASE, "revision": DATA_REVISION},
        "window": WINDOW, "chunk": CHUNK, "cuts": CUTS,
        "o1": [{**r, "set": "A"} for r in set_a] + [{**r, "set": "B"} for r in set_b],
        "calibration": calibration,
        "capacity": capacity,
    }
    for group in ("o1", "calibration", "capacity"):
        for r in selection[group]:
            r["response_length"] = hr.response_length(r)
            r["cuts"] = hr.cuts_for(r["response_length"], CUTS, WINDOW)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(target, selection)
    return selection


def domain_rows(domain):
    rows = hr.load_release_rows(DATA_REPO, DATA_RELEASE, DATA_REVISION,
                                subsets=range(1), splits=("train",))
    return [r for r in rows if r["domain"] == domain]


# --------------------------------------------------------------------- vLLM


class Extractor:
    def __init__(self, args, target_path):
        self.args, self.target_path = args, target_path
        self.shared = Path(f"/tmp/headroom-states-{os.getpid()}")  # noqa: S108
        self.process = None

    def __enter__(self):
        args = self.args
        provenance = args.out / "provenance" / "vllm"
        provenance.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, str(REPO / "scripts/launch_vllm.py"), "train",
            self.target_path, "--target-layer-ids", "2", "18", "33",
            "--include-last-layer", "--hidden-states-backend", "file",
            "--hidden-states-path", str(self.shared),
            "--provenance-dir", str(provenance), "--",
            "--served-model-name", TARGET, "--host", "127.0.0.1",
            "--port", str(args.port), "--dtype", "bfloat16",
            "--max-model-len", str(getattr(args, "max_model_len", 8193)),
            "--max-num-batched-tokens", str(getattr(args, "max_model_len", 8193)),
            "--max-num-seqs", "128", "--gpu-memory-utilization",
            str(args.gpu_memory_utilization), "--enforce-eager",
            "--no-enable-prefix-caching", "--no-enable-chunked-prefill",
        ]
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", args.port)) == 0:
                raise ValueError(f"Port {args.port} is occupied")
        self.log = (args.local / "vllm.log").open("a")
        self.process = subprocess.Popen(command, cwd=REPO, stdout=self.log,  # noqa: S603
                                        stderr=subprocess.STDOUT,
                                        start_new_session=True)
        wait_ready(self.process, args.port, 1800)
        log("vLLM extractor ready")
        return hr.StateExtractor(f"http://127.0.0.1:{args.port}/v1", TARGET,
                                 self.shared, layers=len(LAYERS))

    def __exit__(self, *exc):
        stop_owned(self.process)
        self.log.close()


def drafter_for(target_path, drafter_path):
    return hr.Drafter(target_path, drafter_path, modules=MODULES, rank=32, alpha=64,
                      dropout=0.05, attn_impl="simple_flex_attention", ttt_steps=3,
                      ttt_decay=1.0, loss_fn="lk_hybrid", layer_ids=LAYERS,
                      device="cuda", noise_std=0.05)


def save_factors(path, factors, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    torch.save({"factors": {n: tuple(t.cpu() for t in p) for n, p in factors.items()},
                **meta}, pending)
    pending.replace(path)


def load_factors(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {n: tuple(t.to(device) for t in p) for n, p in state["factors"].items()}


# ------------------------------------------------------------------- stages


def stage_domain(args, ctx):
    for domain in hr.DOMAINS:
        target = args.out / "domain" / f"{domain}.pt"
        if target.exists():
            continue
        rows = {r["key"]: r for r in domain_rows(domain)}
        states = hr.StreamingStates(ctx["extractor"], rows,
                                    capacity_gib=args.ram_gib)
        log(f"domain {domain}: {len(rows)} rows, {args.domain_updates} updates")
        started = time.perf_counter()
        factors, history = hr.train_static(
            ctx["drafter"], states, rows, sorted(rows), ctx["static"],
            updates=args.domain_updates, lr=1e-4, seed=42, log=log)
        states.close()
        save_factors(target, factors, domain=domain, updates=args.domain_updates,
                     start=f"{R01_REPO}/{R01_STEP}", lr=1e-4, warmup=20,
                     history=history, seconds=time.perf_counter() - started)
        log(f"domain {domain}: saved; final loss {history[-1]:.4f}")


def payloads_for(ctx, rows):
    store = ctx.setdefault("payloads", {})
    missing = [r for r in rows if r["key"] not in store]
    if missing:
        started = time.perf_counter()
        ctx["extractor"].extract_many(missing, store=store)
        log(f"extracted {len(missing)} rows in {time.perf_counter() - started:.0f}s")
    return store


def stage_calibrate(args, ctx):
    target = args.out / "calibration.json"
    if target.exists():
        return json.loads(target.read_text())
    rows = ctx["selection"]["calibration"]
    store = payloads_for(ctx, rows)
    # First pass (3e-4..3e-3 / 3e-3..3e-2) showed prefix and TTS fits hurting
    # the next window more with every step/lr increase; extend the grid down.
    grid = {"full": [3e-5, 1e-4, 3e-4, 1e-3], "core": [3e-4, 1e-3, 3e-3, 1e-2]}
    checkpoints = [5, 10, 20, 30]
    started = time.perf_counter()
    table = hr.calibrate(ctx["drafter"], [(store[r["key"]], r) for r in rows],
                         ctx["static"], window=WINDOW, grid=grid,
                         checkpoints=checkpoints, chunk=CHUNK)
    choice = {"static": table.get("static|start|0|0")}
    for mode in ("prefix", "hindsight", "tts"):
        for family in grid:
            best = max((k for k in table if k.startswith(f"{mode}|{family}|")),
                       key=lambda k: table[k])
            _, _, lr, steps = best.split("|")
            choice[f"{mode}_{family}"] = {"lr": float(lr), "steps": int(steps),
                                          "tau": table[best]}
    # One step budget per mode (the larger of the two families' choices).
    steps = {mode: max(choice[f"{mode}_{f}"]["steps"] for f in grid)
             for mode in ("prefix", "hindsight")}
    result = {"grid": grid, "checkpoints": checkpoints, "table": table,
              "choice": choice, "steps": steps,
              "seconds": time.perf_counter() - started,
              "rows": [r["key"] for r in rows]}
    write_json(target, result)
    log(f"calibration: {json.dumps(choice)} steps={steps}")
    return result


def stage_o1(args, ctx):
    calibration = json.loads((args.out / "calibration.json").read_text())
    lrs = {k: v["lr"] for k, v in calibration["choice"].items() if isinstance(v, dict)}
    steps = calibration["steps"]
    domains = {d: load_factors(args.out / "domain" / f"{d}.pt", "cuda")
               for d in hr.DOMAINS}
    records = args.out / "o1" / "records.jsonl"
    records.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if records.exists():
        done = {json.loads(line)["key"] for line in records.read_text().splitlines()
                if line.strip()}
    rows = [r for r in ctx["selection"]["o1"] if r["key"] not in done]
    log(f"o1: {len(done)} rows done, {len(rows)} to go; steps={steps} lrs={lrs}")
    for position in range(0, len(rows), 16):
        block = rows[position:position + 16]
        store = payloads_for(ctx, block)
        for row in block:
            started = time.perf_counter()
            out = hr.o1_row(ctx["drafter"], store[row["key"]], row,
                            static=ctx["static"], domain_adapter=domains[row["domain"]],
                            cuts=row["cuts"], window=WINDOW, steps=steps, lrs=lrs,
                            chunk=CHUNK)
            with records.open("a") as handle:
                for item in out:
                    handle.write(json.dumps({**item, "set": row["set"]}) + "\n")
            log(f"o1 {row['key']} ({row['domain']}, {row['response_length']} tokens, "
                f"cuts={row['cuts']}): {time.perf_counter() - started:.1f}s")
            del store[row["key"]]


def stage_capacity(args, ctx):  # noqa: C901
    from speculators.generator.compact import CompactLoRAGenerator  # noqa: PLC0415
    from speculators.generator.config import Architecture  # noqa: PLC0415

    rows = ctx["selection"]["capacity"]
    by_key = {r["key"]: r for r in rows}
    store = payloads_for(ctx, rows)
    drafter = ctx["drafter"]
    device = drafter.device
    out = args.out / "capacity"
    out.mkdir(parents=True, exist_ok=True)
    if args.capacity_plan:
        plan = [(int(n), kind) for n, kind in
                (item.split(":") for item in args.capacity_plan.split(","))]
    else:
        plan = [(64, kind) for kind in ("static", "codes", "generator")]
        plan += [(512, kind) for kind in ("static", "codes", "generator", "shuffled")]
    tag = f"-lr{args.generator_lr:g}" if args.generator_lr != 3e-4 else ""
    if args.dynamic_rank:
        tag += f"-dyn{args.dynamic_rank}"
    if args.condition_dim != 64:
        tag += f"-c{args.condition_dim}"
    for n, kind in plan:
        target = out / f"n{n}-{kind}{tag if kind != 'static' else ''}.json"
        if target.exists():
            continue
        keys = [r["key"] for r in rows[:n]]
        updates = args.capacity_updates[str(n)]
        started = time.perf_counter()
        start_scores = hr.per_sample_scores(drafter, store, by_key, keys,
                                            factors_fn=lambda _: ctx["static"])
        if kind == "static":
            factors, history = hr.memorise(
                drafter, store, by_key, keys, kind="static", start=ctx["static"],
                updates=updates, batch_size=16, lr=args.static_lr, seed=n, log=log)
            scores = hr.per_sample_scores(drafter, store, by_key, keys,
                                          factors_fn=lambda _, f=factors: f)
        else:
            torch.manual_seed(n)
            generator = CompactLoRAGenerator(
                3 * 4096, drafter.shapes, 32,
                Architecture(kind="core", dynamic_rank=args.dynamic_rank,
                             condition_dim=args.condition_dim), 8).to(device)
            generator.load_static({k: tuple(t.cpu() for t in v)
                                   for k, v in ctx["static"].items()})
            for p in (*generator.static_a.values(), *generator.static_b.values()):
                p.requires_grad_(False)
            codes = (hr.FreeCodes(n, args.condition_dim).to(device)
                     if kind == "codes" else None)
            summaries = hr.summary_tensor(store, by_key, keys, device)
            pairing = None
            if kind == "shuffled":
                order = list(range(n))
                random.Random(7).shuffle(order)
                pairing = [order[(order.index(i) + 1) % n] for i in range(n)]
            mode = "codes" if kind == "codes" else "generator"
            _, history = hr.memorise(
                drafter, store, by_key, keys, kind=mode, generator=generator,
                codes=codes, updates=updates, batch_size=16, lr=args.generator_lr,
                seed=n, summaries=summaries, pairing=pairing, log=log)
            generator.eval()

            def factors_fn(i, g=generator, c=codes, s=summaries, pr=pairing, m=mode):
                with torch.no_grad():
                    f = hr.sample_factors(g, [i], kind=m, codes=c, summaries=s,
                                          pairing=pr)
                return {k: tuple(t[0] for t in v) for k, v in f.items()}

            scores = hr.per_sample_scores(drafter, store, by_key, keys,
                                          factors_fn=factors_fn)
        write_json(target, {
            "n": n, "kind": kind, "updates": updates, "batch_size": 16,
            "dynamic_rank": args.dynamic_rank, "condition_dim": args.condition_dim,
            "lr": args.static_lr if kind == "static" else args.generator_lr,
            "history": history, "start_scores": start_scores, "scores": scores,
            "start_tau": hr.mean_tau(start_scores), "tau": hr.mean_tau(scores),
            "seconds": time.perf_counter() - started,
        })
        log(f"capacity n={n} {kind}: tau {hr.mean_tau(start_scores):.4f} -> "
            f"{hr.mean_tau(scores):.4f}; final loss {history[-1]:.4f}")


REFRESH_ARMS = {  # name: (reads response prefix, constant condition)
    "prefix": (True, False), "prompt": (False, False), "null": (False, True)}


def stage_refresh(args, ctx):
    """Refresh generator (reads prompt + response[0, t)) vs prompt-only and
    null-condition generators, all frozen-static cores from R01 trained on the
    same random windows of R01's training rows, then scored on the O1 rows."""
    from speculators.generator.compact import CompactLoRAGenerator  # noqa: PLC0415
    from speculators.generator.config import Architecture  # noqa: PLC0415

    suffix = (f"-dyn{args.dynamic_rank}" if args.dynamic_rank else "") + (
        f"-{args.variant}" if args.variant else "")
    out = args.out / ("refresh" + suffix)
    out.mkdir(parents=True, exist_ok=True)
    drafter = ctx["drafter"]
    arms = [a for a in args.refresh_arms.split(",") if a]
    train_rows = None
    for name in arms:
        prefix, constant = REFRESH_ARMS[name]
        final = out / f"{name}.json"
        if final.exists():
            continue
        torch.manual_seed(42)
        generator = CompactLoRAGenerator(
            3 * 4096, drafter.shapes, 32,
            Architecture(kind="core", freeze_static=True, constant_condition=constant,
                         dynamic_rank=args.dynamic_rank), 8).to(drafter.device)
        generator.load_static({k: tuple(t.cpu() for t in v)
                               for k, v in ctx["static"].items()})
        if train_rows is None:
            train_rows = {r["key"]: r for d in hr.DOMAINS for r in domain_rows(d)}
        states = hr.StreamingStates(ctx["extractor"], train_rows,
                                    capacity_gib=args.ram_gib)
        started = time.perf_counter()
        history = hr.train_refresh(
            drafter, states, train_rows, sorted(train_rows), generator,
            prefix=prefix, updates=args.refresh_updates, batch_size=16, lr=1e-4,
            seed=42, window=WINDOW, log=log, checkpoint=out / f"{name}.pt",
            reader_steps=args.reader_steps, reader_until=args.reader_until,
            vicreg=args.vicreg, advantage=args.advantage)
        states.close()
        seconds = time.perf_counter() - started
        label = f"gen_{name}" + suffix.replace("-", "_")
        records = out / f"{name}.records.jsonl"
        records.unlink(missing_ok=True)
        rows = ctx["selection"]["o1"]
        for position in range(0, len(rows), 16):
            block = rows[position:position + 16]
            store = payloads_for(ctx, block)
            with records.open("a") as handle:
                for row in block:
                    for item in hr.refresh_records(
                            drafter, store[row["key"]], row, generator,
                            name=label,
                            prefix=prefix, cuts=row["cuts"],
                            window=WINDOW):
                        handle.write(json.dumps({**item, "set": row["set"]}) + "\n")
        probe_rows = {r["key"]: r for r in rows}
        probe_store = payloads_for(ctx, rows)
        probe, stats = hr.generator_probe(drafter, probe_store, probe_rows, generator,
                                          name=label, prefix=prefix, window=WINDOW)
        with (out / f"{name}.probe.jsonl").open("w") as handle:
            for item in probe:
                handle.write(json.dumps(item) + "\n")
        ctx["payloads"] = {}
        log(f"refresh {name} probe: {stats}")
        write_json(final, {"arm": name, "prefix": prefix, "constant": constant,
                           "label": label, "probe": stats,
                           "reader_steps": args.reader_steps,
                           "reader_until": args.reader_until, "vicreg": args.vicreg,
                           "advantage": args.advantage,
                           "updates": args.refresh_updates, "batch_size": 16,
                           "lr": 1e-4, "warmup": 100, "window": WINDOW,
                           "cut_granularity": 128, "p_zero": 0.25,
                           "dynamic_rank": args.dynamic_rank,
                           "history": history, "train_seconds": seconds,
                           "start": f"{R01_REPO}/{R01_STEP}"})
        log(f"refresh {name}: done; final loss {history[-1]:.4f}")


STAGES = {"domain": stage_domain, "calibrate": stage_calibrate, "o1": stage_o1,
          "capacity": stage_capacity, "refresh": stage_refresh}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", type=Path, default=Path("/content/headroom-local"))
    parser.add_argument("--stages", default="prepare,domain,calibrate,o1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--domain-updates", type=int, default=300)
    parser.add_argument("--ram-gib", type=float, default=60.0)
    parser.add_argument("--capacity-updates", type=json.loads,
                        default={"64": 300, "512": 600})
    parser.add_argument("--static-lr", type=float, default=1e-4)
    parser.add_argument("--generator-lr", type=float, default=3e-4)
    parser.add_argument("--capacity-plan", default="",
                        help="comma list of N:kind, e.g. 64:codes,64:generator")
    parser.add_argument("--refresh-updates", type=int, default=1500)
    parser.add_argument("--refresh-arms", default="prefix,prompt,null")
    parser.add_argument("--dynamic-rank", type=int, default=0)
    parser.add_argument("--condition-dim", type=int, default=64)
    parser.add_argument("--variant", default="", help="refresh output/record tag")
    parser.add_argument("--reader-steps", type=int, default=0, help="M2")
    parser.add_argument("--reader-until", type=int, default=0, help="M2")
    parser.add_argument("--vicreg", type=float, default=0.0, help="M3 weight")
    parser.add_argument("--advantage", type=float, default=0.0, help="M4 weight")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.local.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    stages = args.stages.split(",")
    selection = stage_prepare(args)
    log(f"selection: o1={len(selection['o1'])} rows, "
        f"calibration={len(selection['calibration'])}, "
        f"capacity={len(selection['capacity'])}")
    if stages == ["prepare"]:
        return 0
    target_path, drafter_path = models()
    with Extractor(args, target_path) as extractor:
        drafter = drafter_for(target_path, drafter_path)
        static = hr.load_static_factors(r01_checkpoint(args.out), drafter.paths)
        static = {n: tuple(t.to(drafter.device) for t in p) for n, p in static.items()}
        ctx = {"extractor": extractor, "drafter": drafter, "static": static,
               "selection": selection}
        for stage in stages:
            if stage == "prepare":
                continue
            log(f"stage {stage}: start")
            STAGES[stage](args, ctx)
            log(f"stage {stage}: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
