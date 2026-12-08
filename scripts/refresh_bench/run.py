"""EAGLE3 refresh benchmark runner (plan "EAGLE3 Refresh Benchmark", 7 Dec 2026).

Stages (each resumable; small outputs under --out, large ones under --local):

  prepare   rows of the thinking release -> selection.json + token stores
            (24K training cut rows, validation, long test, paired subset,
            TTS calibration rows, overfit rows, short test)
  features  UltraBERT window features (W = 512/1,024/2,048) for every
            training cut, eval refresh point and 3a point (GPU, no vLLM)
  lastfeat  last-token target states at the same eval points (+ a training
            sample for the null control's mean condition)
  train     arms trained together in one pass over the training cut rows:
            f3 (static-think) and the big generators last/ub512/ub1024/ub2048
  routers   D4 (one LoRA per domain) and D16 (per domain and answer phase) on
            the rows F3 saw; eval arms d4 / d16 pick them by true domain and cut
  eval      score arms on the long test (and short test): f1, f2, f3, g-<input>
            and the controls g-<input>:null|shuffled|neighbour
  oracle    prefix oracle from F3 at every cut c > 0 (paired subset)
  rep       3a representation measures (+ neighbour transfer on the GPU)
  overfit   3b: 128 training cut rows, generators/codes/static to a plateau
  ttscal    TTS learning-rate grid per rank on the calibration rows (+ timing)
  tts       TTS per rank on the paired subset

Example: python scripts/refresh_bench/run.py --out /content/drive/.../refresh-bench \
           --stages prepare,features
"""

import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "headroom"))
import run as base  # noqa: E402

from speculators.bank.artifacts import write_json  # noqa: E402
from speculators.generator import headroom as hr  # noqa: E402
from speculators.generator import refresh_bench as rb  # noqa: E402

THINK_REPO = "erdem-erdem/dyn-spec-qwen3-8b-thinking-v1"
THINK_RELEASE = "t0001-nemotron-100k"
THINK_REVISION = "b927a3dd9e9b41416d29254a030e6dcf18fee336"
TRAIN_PER_DOMAIN = 6000
VAL_SUBSETS, TEST_SUBSETS = (0, 2, 4), (1, 3, 5)
PAIRED_PER_DOMAIN = 30
OVERFIT_PER_DOMAIN = 32
EVAL_MAX_LEN = 20480
INPUTS = ("last", "ub512", "ub1024", "ub2048")
TTS_RANKS = (16, 32, 64, 128)
TTS_GRID = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
ORACLE_STEPS, ORACLE_LR = 20, 1e-4

log = base.log


# ------------------------------------------------------------------ prepare


def release_index(repo, release, revision, token):
    """[(domain, subset, split, artifact)] from each domain's data.json."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    out = []
    for domain in hr.DOMAINS:
        record = json.loads(Path(hf_hub_download(
            repo, f"releases/{release}/{domain}/data.json", repo_type="dataset",
            revision=revision, token=token)).read_text())
        for artifact in record["artifacts"]:
            path = artifact["path"]
            subset = int(path.split("/")[-2].rsplit("-", 1)[1])
            out.append((domain, subset, Path(path).stem, artifact))
    return out


def read_artifact(repo, artifact, token, columns, revision=THINK_REVISION):
    import hashlib  # noqa: PLC0415

    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = Path(hf_hub_download(repo, artifact["path"], repo_type="dataset",
                                revision=artifact.get("revision", revision),
                                token=token))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != artifact["sha256"]:
        raise ValueError(f"Checksum mismatch for {artifact['path']}")
    return pq.read_table(path, columns=columns)


def scan(repo, index, token, wanted):
    """Light metadata of every row in the wanted (domain, subset, split)."""
    rows = []
    for domain, subset, split, artifact in index:
        if not wanted(domain, subset, split):
            continue
        table = read_artifact(repo, artifact, token,
                              ["prompt_length", "metadata", "seq_len"])
        for position, item in enumerate(table.to_pylist()):
            if isinstance(item["metadata"], str):
                item["metadata"] = json.loads(item["metadata"])
            rows.append({"key": f"{domain}-{subset:05d}/{split}/{position}",
                         "domain": domain, "subset": subset, "split": split,
                         "position": position, "path": artifact["path"],
                         "prompt_length": int(item["prompt_length"]),
                         "length": int(item["seq_len"]),
                         "finish_reason": item["metadata"]["finish_reason"]})
    return rows


def fill_store(repo, index, token, rows, ends):
    """TokenStore of ``rows`` truncated at ``ends[key]``, reading each file once."""
    by_path = {}
    for row in rows:
        by_path.setdefault(row["path"], []).append(row)
    artifacts = {a["path"]: a for *_, a in index}
    store = rb.TokenStore()
    for path, members in sorted(by_path.items()):
        table = read_artifact(repo, artifacts[path], token, ["input_ids", "loss_mask"])
        taken = table.take([r["position"] for r in members])
        ids, masks = taken.column("input_ids"), taken.column("loss_mask")
        for i, row in enumerate(members):
            end = ends[row["key"]]
            store.add(row["key"], row["domain"], row["prompt_length"],
                      ids[i].values.to_numpy()[:end], masks[i].values.to_numpy()[:end],
                      length_full=row["length"], finish_reason=row["finish_reason"])
    return store.freeze()


def balanced(rows, per_domain, seed, tag):
    out = []
    for domain in hr.DOMAINS:
        pool = sorted((r for r in rows if r["domain"] == domain), key=lambda r: r["key"])
        if len(pool) < per_domain:
            raise ValueError(f"{tag} {domain}: {len(pool)} rows, need {per_domain}")
        out += random.Random(f"{tag}/{seed}/{domain}").sample(pool, per_domain)
    return sorted(out, key=lambda r: r["key"])


def stage_prepare(args):
    target = args.out / "selection.json"
    if target.exists():
        return json.loads(target.read_text())
    token = os.environ.get("THINK_HF_TOKEN") or os.environ.get("HF_TOKEN")
    index = release_index(THINK_REPO, THINK_RELEASE, args.revision, token)
    log(f"release: {len(index)} artifacts; splits "
        f"{sorted({(s, sp) for _, s, sp, _ in index})}")
    finished = lambda r: r["finish_reason"] == "stop"  # noqa: E731 -- drop 32K-cap rows
    train_all = [r for r in scan(THINK_REPO, index, token,
                                 lambda d, s, sp: sp == "train") if finished(r)]
    val = [r for r in scan(THINK_REPO, index, token,
                           lambda d, s, sp: sp != "train" and s in VAL_SUBSETS)]
    test = [r for r in scan(THINK_REPO, index, token,
                            lambda d, s, sp: sp != "train" and s in TEST_SUBSETS)]
    log(f"scanned: train {len(train_all)} finished, validation {len(val)}, "
        f"test {len(test)}")
    train = balanced(train_all, args.train_per_domain, 0, "train")
    meta = {r["key"]: r for r in train}
    cuts, ends = {}, {}
    for key in sorted(meta):
        c = rb.training_cut(meta[key]["prompt_length"], meta[key]["length"],
                            random.Random(f"cut/0/{key}"))
        if c is not None:
            cuts[key] = c
            ends[key] = min(meta[key]["prompt_length"] + c + rb.TRAIN_SPAN,
                            meta[key]["length"])
    train = [r for r in train if r["key"] in cuts]
    eval_rows = [r for r in val + test if finished(r)]
    eval_cuts = {r["key"]: rb.eval_cuts(r, max_len=EVAL_MAX_LEN) for r in eval_rows}
    eval_ends = {r["key"]: r["prompt_length"] + max(eval_cuts[r["key"]]) + rb.WINDOW
                 for r in eval_rows if eval_cuts[r["key"]]}
    test_keys = [r["key"] for r in test if finished(r) and eval_cuts[r["key"]]]
    test_rows = [r for r in test if r["key"] in set(test_keys)]
    paired = balanced(test_rows, PAIRED_PER_DOMAIN, 0, "paired")
    val_rows = [r for r in val if finished(r) and eval_cuts[r["key"]]]
    calib = sorted((r for r in val_rows if r["length"] - r["prompt_length"] >= 4096),
                   key=lambda r: r["key"])
    calib = random.Random("calib/0").sample(calib, 6)
    overfit = balanced([meta[k] for k in sorted(cuts)], OVERFIT_PER_DOMAIN, 0,
                       "overfit")
    args.local.mkdir(parents=True, exist_ok=True)
    log("reading training tokens")
    fill_store(THINK_REPO, index, token, train, ends).save(args.local / "train.npz")
    log("reading eval tokens")
    keep = [r for r in eval_rows if eval_cuts[r["key"]]]
    fill_store(THINK_REPO, index, token, keep, eval_ends).save(args.local / "eval.npz")
    selection = {
        "data": {"repo": THINK_REPO, "release": THINK_RELEASE, "revision": args.revision},
        "train": sorted(cuts), "train_cuts": cuts,
        "validation": sorted(r["key"] for r in val_rows),
        "test": sorted(test_keys), "paired": [r["key"] for r in paired],
        "calibration": sorted(r["key"] for r in calib),
        "overfit": [r["key"] for r in overfit],
        "eval_cuts": {k: v for k, v in eval_cuts.items() if v},
        "counts": {"train_finished": len(train_all), "validation": len(val),
                   "test": len(test), "test_scored": len(test_keys)},
    }
    # The short-test release can sit in another account than HF_TOKEN's.
    saved = os.environ.get("HF_TOKEN")
    if os.environ.get("SHORT_HF_TOKEN"):
        os.environ["HF_TOKEN"] = os.environ["SHORT_HF_TOKEN"]
    try:
        short = base.stage_prepare(argparse.Namespace(out=args.out / "short"))
    finally:
        if saved is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = saved
    store = rb.TokenStore()
    for r in short["o1"]:
        if r["set"] == "A":
            # Prefixed: first-pass keys use the same "<domain>-<subset>/<split>/<i>"
            # form as the thinking release and would collide with its rows.
            store.add(f"short/{r['key']}", r["domain"], r["prompt_length"], r["input_ids"],
                      r["loss_mask"], cuts=r["cuts"])
    store.freeze().save(args.local / "short.npz")
    selection["short"] = sorted(store.meta)
    write_json(target, selection)
    log(f"prepare: {selection['counts']}, train {len(cuts)}, test {len(test_keys)}")
    return selection


# ------------------------------------------------------------------ context


def stores(args):
    cache = getattr(args, "_stores", None)
    if cache is None:
        cache = {name: rb.TokenStore.load(args.local / f"{name}.npz")
                 for name in ("train", "eval", "short")}
        args._stores = cache  # noqa: SLF001
    return cache


def eval_points(selection, key, cuts):
    """Refresh points plus the 3a points c - W."""
    points = set(rb.refresh_points(cuts))
    if key in set(selection["test"]):
        points |= {c - w for c in cuts for w in rb.UB_WINDOWS if c - w >= 0}
    return sorted(points)


def all_eval_points(selection, st):
    out = []
    for key, cuts in sorted(selection["eval_cuts"].items()):
        out += [(key, o) for o in eval_points(selection, key, cuts)]
    for key in selection["short"]:
        cuts = st["short"].meta[key]["cuts"]
        out += [(key, o) for o in rb.refresh_points(cuts)]
    return out


def feature_path(args, name):
    return args.local / "features" / f"{name}.pt"


def load_features(args, name):
    cache = getattr(args, "_features", {})
    if name not in cache:
        cache[name] = rb.FeatureTable.load(feature_path(args, name))
        args._features = cache  # noqa: SLF001
    return cache[name]


# ----------------------------------------------------------------- features


def stage_features(args, selection):
    from transformers import AutoTokenizer  # noqa: PLC0415

    st = stores(args)
    target_path, _ = base.models()
    tokenizer = AutoTokenizer.from_pretrained(target_path)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)  # noqa: E731
    encoder = None
    combined = rb.TokenStore()
    for name in ("train", "eval", "short"):
        combined.meta.update({k: {**m, "source": name} for k, m in st[name].meta.items()})

    class Union:  # tokens of any store by key
        meta = combined.meta

        @staticmethod
        def tokens(key):
            return st[combined.meta[key]["source"]].tokens(key)

    points = [(k, selection["train_cuts"][k]) for k in selection["train"]]
    points += all_eval_points(selection, st)
    for width in rb.UB_WINDOWS:
        path = feature_path(args, f"ub{width}")
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if encoder is None:
            encoder = rb.UltraBERT(max_length=args.ub_max_length)
            log(f"UltraBERT max_length {encoder.max_length}")
        table = rb.ultrabert_features(encoder, decode, Union, points, width, log=log)
        table.save(path)
        write_json(args.out / "features" / f"ub{width}.json",
                   {**table.meta, "points": len(table.index),
                    "max_length": encoder.max_length})


def stage_lastfeat(args, selection, ctx):
    """Last-token target states at every eval point, plus the training sample
    used for the null control's mean condition."""
    path = feature_path(args, "last")
    if path.exists():
        return
    st = stores(args)
    items = []
    groups = [("eval", k, eval_points(selection, k, c))
              for k, c in sorted(selection["eval_cuts"].items())]
    groups += [("short", k, rb.refresh_points(st["short"].meta[k]["cuts"]))
               for k in selection["short"]]
    sample = rb_sample_train(selection)
    groups += [("train", k, [selection["train_cuts"][k]]) for k in sample]
    rows = {k: st[s].row(k) for s, k, _ in groups}
    started = time.perf_counter()
    for position in range(0, len(groups), 16):
        block = groups[position:position + 16]
        store = ctx["extractor"].extract_many([rows[k] for _, k, _ in block])
        for _, key, offsets in block:
            p = rows[key]["prompt_length"]
            for offset in offsets:
                items.append((f"{key}@{offset}",
                              rb.last_token_vector(store[key], p, offset)))
        log(f"lastfeat {position + len(block)}/{len(groups)} rows "
            f"({time.perf_counter() - started:.0f}s)")
    table = rb.FeatureTable.build(items, {"kind": "last", "layers": [2, 18, 33]})
    table.index = {k: i for i, (k, _) in enumerate(items)}
    table.save(path)
    write_json(args.out / "features" / "last.json",
               {**table.meta, "points": len(table.index), "train_sample": sample})


def rb_sample_train(selection, per_domain=64):
    by_domain = {}
    for key in selection["train"]:
        by_domain.setdefault(key.split("-")[0], []).append(key)
    out = []
    for domain in hr.DOMAINS:
        pool = sorted(by_domain.get(domain, []))
        out += random.Random(f"nullsample/{domain}").sample(pool, min(per_domain,
                                                                      len(pool)))
    return sorted(out)


# -------------------------------------------------------------- generators


def input_dim(name):
    return 3 * 4096 if name == "last" else 768 * len(rb.UB_LAYERS)


def make_generator(ctx, name, static):
    torch.manual_seed(42)
    generator = rb.BigGenerator(input_dim(name), ctx["drafter"].shapes, static, rank=32)
    return generator.to(ctx["drafter"].device)


def training_inputs(args, name, selection, states, rows):
    cuts = selection["train_cuts"]
    if name == "last":
        def inputs(key):
            p = rows[key]["prompt_length"]
            return rb.last_token_vector(states.get(key), p, cuts[key]), p + cuts[key]
        return inputs
    table = load_features(args, name)

    def inputs(key):
        return table.get(key, cuts[key]).float(), rows[key]["prompt_length"] + cuts[key]
    return inputs


def probe_every(args, name, generator, selection):
    """Every 100 updates: condition effective rank and domain accuracy on the
    eval inputs at the long-test cuts (no drafter needed)."""
    table = load_features(args, name)
    st = stores(args)
    keys = [(k, c) for k in selection["paired"] for c in selection["eval_cuts"][k]]
    vectors = torch.stack([table.get(k, c).float() for k, c in keys])
    lengths = torch.tensor([st["eval"].meta[k]["prompt_length"] + c for k, c in keys])
    domains = [st["eval"].meta[k]["domain"] for k, _ in keys]

    def every(update, arm):
        if update % 100:
            return None
        device = next(arm.generator.parameters()).device
        out = rb.condition_probe(arm.generator, vectors.to(device), lengths.to(device),
                                 domains)
        arm.generator.train()
        return {f"probe/{k}": v for k, v in out.items()}
    return every


def stage_train(args, selection, ctx):
    st = stores(args)
    names = [a for a in args.arms.split(",") if a]
    final = {a: args.local / "train" / f"{a}.pt" for a in names}
    todo = [a for a in names if not (args.out / "train" / f"{a}.json").exists()]
    if not todo:
        return
    (args.local / "train").mkdir(parents=True, exist_ok=True)
    keys = selection["train"]
    if args.train_rows:
        keys = sorted(random.Random("subsample/0").sample(keys, args.train_rows))
    order = list(keys)
    random.Random(42).shuffle(order)
    rows = rb.RowView(st["train"], {k: st["train"].meta[k]["length"] for k in keys})
    states = hr.StreamingStates(ctx["extractor"], rows, capacity_gib=args.ram_gib)
    arms = []
    for i, name in enumerate(todo):
        checkpoint = final[name]
        if name == "f3":
            arms.append(rb.Arm(name, start=ctx["static"], checkpoint=checkpoint))
            continue
        generator = make_generator(ctx, name, ctx["static"])
        arms.append(rb.Arm(
            name, generator=generator,
            inputs=training_inputs(args, name, selection, states, rows),
            dynamics=rb.StaggeredDynamics(generator.inner, args.dynamics_every,
                                          offset=i * 7),
            checkpoint=checkpoint, every=probe_every(args, name, generator, selection)))
    started = time.perf_counter()
    rb.train_cuts(ctx["drafter"], states, rows, selection["train_cuts"], order, arms,
                  batch_size=args.batch_size, log=log,
                  max_updates=args.train_max_updates or None)
    states.close()
    for arm in arms:
        write_json(args.out / "train" / f"{arm.name}.json", {
            "arm": arm.name, "updates": arm.progress, "batch_size": args.batch_size,
            "rows": len(keys), "lr": arm.lr, "warmup": 100, "loss": "lk_hybrid",
            "start": f"{base.R01_REPO}/{base.R01_STEP}", "history": arm.history,
            "extra": arm.extra, "seconds_total_pass": time.perf_counter() - started})
        if arm.generator is None:
            base.save_factors(args.local / "train" / "f3_factors.pt", arm.factors(),
                              updates=arm.progress, rows=len(keys))
        log(f"train {arm.name}: {arm.progress} updates, final loss {arm.history[-1]:.4f}")


# ---------------------------------------------------------------- routers
#
# Reference ladder for the generators (plan revision, 8 Dec 2026):
#   D4  = one LoRA per domain, picked by the row's true domain;
#   D16 = one LoRA per (domain, answer phase), picked by true domain and the cut.
# Same data as F3: each domain LoRA trains from R01 on its domain's rows among
# the rows F3 saw (the first ``f3 updates x batch`` rows of the F3 order), one
# pass, warm-up 100; each phase LoRA continues its domain LoRA on that domain's
# rows whose cut falls in the phase, one pass, warm-up 10.

PHASES = (0, 1024, 4096, 8192)  # phase k covers cuts [PHASES[k], PHASES[k + 1])


def phase_of(cut):
    return max(k for k, lo in enumerate(PHASES) if cut >= lo)


def f3_rows(args, selection):
    """The training rows F3 saw, in F3's order."""
    keys = selection["train"]
    if args.train_rows:
        keys = sorted(random.Random("subsample/0").sample(keys, args.train_rows))
    order = list(keys)
    random.Random(42).shuffle(order)
    summary = json.loads((args.out / "train" / "f3.json").read_text())
    return order[:summary["updates"] * summary["batch_size"]]


def router_plan(args, selection):
    """[(name, start, rows, warmup)] for every D4 and D16 LoRA."""
    st = stores(args)
    seen = f3_rows(args, selection)
    cuts = selection["train_cuts"]
    plan = []
    for domain in hr.DOMAINS:
        rows = [k for k in seen if st["train"].meta[k]["domain"] == domain]
        plan.append((f"d4-{domain}", "r01", rows, 100))
    for domain in hr.DOMAINS:
        rows = [k for k in seen if st["train"].meta[k]["domain"] == domain]
        for k in range(len(PHASES)):
            part = [r for r in rows if phase_of(cuts[r]) == k]
            plan.append((f"d16-{domain}-p{k}", f"d4-{domain}", part, 10))
    return plan


def router_factors(args, ctx, name):
    cache = ctx.setdefault("routers", {})
    if name not in cache:
        path = args.local / "train" / f"{name}_factors.pt"
        cache[name] = base.load_factors(path, "cuda") if path.exists() else None
    return cache[name]


def stage_routers(args, selection, ctx):
    st = stores(args)
    (args.local / "train").mkdir(parents=True, exist_ok=True)
    for name, start, keys, warmup in router_plan(args, selection):
        target = args.out / "train" / f"{name}.json"
        if target.exists():
            continue
        updates = len(keys) // args.batch_size
        if updates < 8:  # under 128 rows: the router falls back to its domain LoRA
            write_json(target, {"arm": name, "updates": 0, "rows": len(keys),
                                "fallback": start})
            log(f"routers {name}: {len(keys)} rows, falls back to {start}")
            continue
        factors = ctx["static"] if start == "r01" else router_factors(args, ctx, start)
        rows = rb.RowView(st["train"], {k: st["train"].meta[k]["length"] for k in keys})
        states = hr.StreamingStates(ctx["extractor"], rows, capacity_gib=args.ram_gib)
        arm = rb.Arm(name, start=factors, checkpoint=args.local / "train" / f"{name}.pt")
        started = time.perf_counter()
        rb.train_cuts(ctx["drafter"], states, rows, selection["train_cuts"], keys, [arm],
                      batch_size=args.batch_size, warmup=warmup, log=log,
                      max_updates=updates)
        states.close()
        base.save_factors(args.local / "train" / f"{name}_factors.pt", arm.factors(),
                          updates=arm.progress, rows=len(keys))
        write_json(target, {
            "arm": name, "updates": arm.progress, "batch_size": args.batch_size,
            "rows": len(keys), "lr": arm.lr, "warmup": warmup, "loss": "lk_hybrid",
            "start": start, "history": arm.history,
            "seconds": time.perf_counter() - started})
        rb.track({f"routers/{name}/final_loss": arm.history[-1],
                  f"routers/{name}/updates": arm.progress})
        log(f"routers {name}: {arm.progress} updates on {len(keys)} rows, "
            f"final loss {arm.history[-1]:.4f}")


def f3_factors(args, ctx):
    if "f3" not in ctx:
        ctx["f3"] = base.load_factors(args.local / "train" / "f3_factors.pt", "cuda")
    return ctx["f3"]


def trained_generator(args, ctx, name):
    cache = ctx.setdefault("generators", {})
    if name not in cache:
        generator = make_generator(ctx, name, ctx["static"])
        saved = torch.load(args.local / "train" / f"{name}.pt", map_location="cpu",
                           weights_only=False)
        generator.load_state_dict(saved["model"])
        cache[name] = generator.eval()
    return cache[name]


# --------------------------------------------------------------------- eval


def mean_condition(args, ctx, name, selection):
    cache = ctx.setdefault("null", {})
    if name not in cache:
        generator = trained_generator(args, ctx, name)
        meta = json.loads((args.out / "features" / "last.json").read_text())
        table = load_features(args, name)
        st = stores(args)
        keys = meta["train_sample"]
        cuts = selection["train_cuts"]
        vectors = torch.stack([table.get(k, cuts[k]).float() for k in keys])
        lengths = torch.tensor([st["train"].meta[k]["prompt_length"] + cuts[k]
                                for k in keys])
        with torch.no_grad():
            cond = generator.conditions(vectors.to(ctx["drafter"].device),
                                        lengths.to(ctx["drafter"].device))
        cache[name] = cond.float().mean(0)
    return cache[name]


def partner(selection, st, key, cut, mode, rows_in_set):
    """Input source for the shuffled / neighbour controls."""
    store = "short" if key in st["short"].meta else "eval"
    meta = st[store].meta

    def cuts_of(k):
        return meta[k]["cuts"] if store == "short" else selection["eval_cuts"][k]

    same = [k for k in rows_in_set if k != key and cut in cuts_of(k)]
    if mode == "shuffled":
        pool = sorted(same)
        return random.Random(f"shuffle/{key}/{cut}").choice(pool) if pool else None
    domain = meta[key]["domain"]
    ordered = sorted(k for k in rows_in_set if meta[k]["domain"] == domain)
    start = ordered.index(key)
    for step in range(1, len(ordered)):
        other = ordered[(start + step) % len(ordered)]
        if cut in cuts_of(other):
            return other
    return None


def adapter_records(args, ctx, selection, name, payload, row, cuts, rows_in_set):
    drafter, st = ctx["drafter"], stores(args)
    if name == "f1":
        f = {n: (a, torch.zeros_like(b)) for n, (a, b) in ctx["static"].items()}
        return rb.score_static(drafter, payload, row, f, cuts, name)
    if name == "f2":
        return rb.score_static(drafter, payload, row, ctx["static"], cuts, name)
    if name == "f3":
        return rb.score_static(drafter, payload, row, f3_factors(args, ctx), cuts, name)
    if name in ("d4", "d16"):
        store = "short" if row["key"] in st["short"].meta else "eval"
        domain = st[store].meta[row["key"]]["domain"]
        out = []
        for c in cuts:
            factors = router_factors(args, ctx, f"d4-{domain}")
            if name == "d16":
                factors = router_factors(args, ctx, f"d16-{domain}-p{phase_of(c)}") \
                    or factors  # phases with too few training rows use D4
            out += rb.score_static(drafter, payload, row, factors, [c], name)
        return out
    if not name.startswith("g-"):
        raise ValueError(f"Unknown arm {name}")
    source, _, control = name[2:].partition(":")
    generator = trained_generator(args, ctx, source)
    table = load_features(args, source)
    store = "short" if row["key"] in st["short"].meta else "eval"
    device = drafter.device
    out = []
    for c in cuts:
        donor = row["key"]
        if control in ("shuffled", "neighbour"):
            donor = partner(selection, st, row["key"], c, control, rows_in_set)
            if donor is None:
                continue
        donor_p = st[store].meta[donor]["prompt_length"]

        def factors_at(offset, d=donor, dp=donor_p, c=c):
            vector = table.get(d, offset).float().to(device)[None]
            length = torch.tensor([dp + offset], device=device)
            with torch.no_grad():
                if control == "null":
                    cond = mean_condition(args, ctx, source, selection)[None]
                    f = generator.factors_from_condition(cond)
                else:
                    f = generator(vector, length)
            return rb.single(f, 0)

        out += rb.score_refresh(drafter, payload, row, factors_at, [c], name)
    return out


def stage_eval(args, selection, ctx):
    st = stores(args)
    names = [a for a in args.eval_arms.split(",") if a]
    for test in args.eval_sets.split(","):
        if test == "short":
            keys, store = selection["short"], "short"
        else:
            keys, store = selection["paired" if args.eval_rows == "paired" else "test"], \
                "eval"
        rows_in_set = list(keys)
        tag = f"{test}-{args.eval_rows if test == 'long' else 'A'}"
        out = args.out / "eval"
        out.mkdir(parents=True, exist_ok=True)
        records = out / f"{tag}.records.jsonl"
        done = {}
        progress = out / f"{tag}.done.jsonl"
        if progress.exists():
            for line in progress.read_text().splitlines():
                item = json.loads(line)
                done.setdefault(item["key"], set()).update(item["arms"])
        todo = [k for k in keys if not set(names) <= done.get(k, set())]
        log(f"eval {tag}: {len(keys) - len(todo)} rows done, {len(todo)} to go")
        pooled, scored = {}, 0
        for position in range(0, len(todo), 8):
            block = todo[position:position + 8]
            rows = {k: st[store].row(k) for k in block}
            payloads = ctx["extractor"].extract_many(list(rows.values()))
            for key in block:
                row = rows[key]
                cuts = row["cuts"] if store == "short" else selection["eval_cuts"][key]
                started = time.perf_counter()
                arms = [n for n in names if n not in done.get(key, set())]
                items = []
                for name in arms:
                    items += adapter_records(args, ctx, selection, name, payloads[key],
                                             row, cuts, rows_in_set)
                with records.open("a") as handle:
                    for item in items:
                        handle.write(json.dumps({**item, "set": tag}) + "\n")
                with progress.open("a") as handle:
                    handle.write(json.dumps({"key": key, "arms": arms, "seconds": round(
                        time.perf_counter() - started, 1)}) + "\n")
                for item in items:
                    if item.get("window", "score") == "score":
                        hr.add_counts(pooled.setdefault(item["adapter"], {}), {
                            k: v for k, v in item.items() if k.endswith(("_sum", "_total"))})
                scored += 1
                rb.track({f"eval/{tag}/rows": scored,
                          f"eval/{tag}/row_seconds": time.perf_counter() - started,
                          **{f"eval/{tag}/tau/{a}": hr.tau(c) for a, c in pooled.items()}})
            log(f"eval {tag}: {position + len(block)}/{len(todo)}")
            del payloads


# ------------------------------------------------------------------- oracle


def stage_oracle(args, selection, ctx):
    st, drafter = stores(args), ctx["drafter"]
    start = f3_factors(args, ctx)
    folder = args.local / "oracle"
    folder.mkdir(parents=True, exist_ok=True)
    records = args.out / "oracle" / "records.jsonl"
    records.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in selection["paired"] if not (folder / f"{safe(k)}.pt").exists()]
    log(f"oracle: {len(selection['paired']) - len(keys)} done, {len(keys)} to go")
    pooled, scored = {}, 0
    for position in range(0, len(keys), 4):
        block = keys[position:position + 4]
        rows = {k: st["eval"].row(k) for k in block}
        payloads = ctx["extractor"].extract_many(list(rows.values()))
        for key in block:
            row, payload = rows[key], payloads[key]
            p = row["prompt_length"]
            fitted, items = {}, []
            started = time.perf_counter()
            for c in selection["eval_cuts"][key]:
                if c == 0:
                    continue
                adapter = hr.fit(drafter, payload, row, start, "full", end=p + c, lo=p,
                                 hi=p + c, steps=ORACLE_STEPS, lr=ORACLE_LR)
                fitted[c] = {n: tuple(t.half().cpu() for t in pair)
                             for n, pair in adapter.items()}
                items += rb.score_static(drafter, payload, row, adapter, [c], "oracle")
            with records.open("a") as handle:
                for item in items:
                    handle.write(json.dumps({**item, "set": "long-paired"}) + "\n")
            torch.save({"key": key, "start": "f3", "steps": ORACLE_STEPS,
                        "lr": ORACLE_LR, "factors": fitted}, folder / f"{safe(key)}.pt")
            for item in items:
                hr.add_counts(pooled, {k: v for k, v in item.items()
                                       if k.endswith(("_sum", "_total"))})
            scored += 1
            rb.track({"oracle/rows": scored, "oracle/tau": hr.tau(pooled) if pooled else 0.0,
                      "oracle/row_seconds": time.perf_counter() - started})
            log(f"oracle {key}: {len(fitted)} cuts, {time.perf_counter() - started:.0f}s")
        del payloads


def safe(key):
    return key.replace("/", "__")


def load_oracles(args, selection):
    out = {}
    for key in selection["paired"]:
        saved = torch.load(args.local / "oracle" / f"{safe(key)}.pt", map_location="cpu",
                           weights_only=True)
        for c, factors in saved["factors"].items():
            out[(key, int(c))] = factors
    return out


# ---------------------------------------------------------------------- rep


def stage_rep(args, selection, ctx):
    st = stores(args)
    meta = st["eval"].meta
    result = {"representations": {}}
    tables = {name: load_features(args, name) for name in INPUTS}
    test = selection["test"]
    oracles = load_oracles(args, selection)
    o_keys = sorted(oracles)
    gram = rb.delta_gram([{n: tuple(t.float() for t in oracles[k][n])
                           for n in oracles[k]} for k in o_keys], scale=2.0)
    reps = {}
    for name, table in tables.items():
        out = {}
        points = [(k, c) for k in test for c in selection["eval_cuts"][k]]
        x = torch.stack([table.get(k, c).float() for k, c in points])
        labels = [meta[k]["domain"] for k, _ in points]
        out["domain_eta2"] = rb.eta_squared(x, labels)
        out["domain_accuracy_5fold"] = rb.kfold_centroid(x, labels)
        out["participation_ratio"] = {
            d: rb.participation_ratio(x[[i for i, v in enumerate(labels) if v == d]])
            for d in hr.DOMAINS}
        retrieval = {}
        for width in rb.UB_WINDOWS:
            for domain in hr.DOMAINS:
                q = [(k, c) for k, c in points if meta[k]["domain"] == domain and c >= width]
                if not q:
                    continue
                for c in sorted({c for _, c in q}):
                    qs = [(k, cc) for k, cc in q if cc == c]
                    cand = [(k, c - width) for k, _ in qs]
                    hit = rb.retrieval_top1(
                        torch.stack([table.get(*a).float() for a in qs]),
                        torch.stack([table.get(*a).float() for a in cand]),
                        [k for k, _ in qs], [k for k, _ in cand])
                    retrieval.setdefault(str(width), []).append(
                        {"domain": domain, "c": c, "n": len(qs), "top1": hit})
        out["retrieval"] = retrieval
        out["retrieval_pooled"] = {
            w: sum(r["top1"] * r["n"] for r in rs) / sum(r["n"] for r in rs)
            for w, rs in retrieval.items()}
        ox = torch.stack([table.get(k, c).float() for k, c in o_keys])
        ox = rb.standardize(ox)
        out["oracle_alignment_cka"] = rb.linear_cka_gram(ox @ ox.T, gram)
        reps[name] = (x, points, ox)
        result["representations"][name] = out
        log(f"rep {name}: {json.dumps({k: v for k, v in out.items() if k != 'retrieval'})}")
    names = list(tables)
    result["cka"] = {f"{a}|{b}": rb.linear_cka(reps[a][0], reps[b][0])
                     for i, a in enumerate(names) for b in names[i + 1:]}
    write_json(args.out / "rep" / "summary.json", result)
    neighbour_transfer(args, selection, ctx, reps, oracles, o_keys)


def neighbour_transfer(args, selection, ctx, reps, oracles, o_keys):
    """Score each cut with its nearest neighbour's oracle (other row, any cut)
    per representation, plus a random other row's oracle."""
    target = args.out / "rep" / "transfer.records.jsonl"
    done = set()
    if target.exists():
        done = {json.loads(x)["key"] for x in target.read_text().splitlines() if x}
    st, drafter = stores(args), ctx["drafter"]
    choice = {}
    for name, (_, _, ox) in reps.items():
        z = torch.nn.functional.normalize(ox, dim=-1)
        sim = z @ z.T
        for i, (k, _) in enumerate(o_keys):
            for j, (k2, _) in enumerate(o_keys):
                if k2 == k:
                    sim[i, j] = -2
        choice[name] = sim.argmax(1).tolist()
    rng = random.Random("transfer/random")
    choice["random"] = [rng.choice([j for j, (k2, _) in enumerate(o_keys) if k2 != k])
                        for k, _ in o_keys]
    by_key = {}
    for i, (k, c) in enumerate(o_keys):
        by_key.setdefault(k, []).append((i, c))
    keys = [k for k in sorted(by_key) if k not in done]
    for position in range(0, len(keys), 4):
        block = keys[position:position + 4]
        rows = {k: st["eval"].row(k) for k in block}
        payloads = ctx["extractor"].extract_many(list(rows.values()))
        with target.open("a") as handle:
            for key in block:
                for i, c in by_key[key]:
                    for name, picks in choice.items():
                        donor = o_keys[picks[i]]
                        f = {n: tuple(t.float().to(drafter.device) for t in pair)
                             for n, pair in oracles[donor].items()}
                        for item in rb.score_static(drafter, payloads[key], rows[key], f,
                                                    [c], f"transfer:{name}"):
                            handle.write(json.dumps({**item, "donor": list(donor)}) + "\n")
        del payloads
        log(f"transfer {position + len(block)}/{len(keys)}")


# ------------------------------------------------------------------ overfit


def stage_overfit(args, selection, ctx):
    st = stores(args)
    keys = selection["overfit"]
    cuts = selection["train_cuts"]
    rows = rb.RowView(st["train"], {k: st["train"].meta[k]["length"] for k in keys})
    out = args.out / "overfit"
    out.mkdir(parents=True, exist_ok=True)
    local = args.local / "overfit"
    local.mkdir(parents=True, exist_ok=True)
    states = hr.StreamingStates(ctx["extractor"], rows, capacity_gib=args.ram_gib)
    kinds = [k for k in args.overfit_kinds.split(",") if k]
    index = {k: i for i, k in enumerate(keys)}
    arms = []
    for i, kind in enumerate(kinds):
        if (out / f"{kind}.json").exists():
            continue
        stop = rb.plateaued
        checkpoint = local / f"{kind}.pt"
        if kind == "static":
            arms.append(rb.Arm(kind, start=ctx["static"], weight_decay=0.0,
                               checkpoint=checkpoint, stop=stop))
            continue
        source = kind.split(":")[0]
        generator = make_generator(ctx, "ub512" if source == "codes" else source,
                                   ctx["static"])
        common = {"generator": generator, "weight_decay": 0.0, "checkpoint": checkpoint,
                  "stop": stop, "dynamics": rb.StaggeredDynamics(
                      generator.inner, args.dynamics_every, offset=i * 5)}
        if source == "codes":
            codes = hr.FreeCodes(len(keys), 64).to(ctx["drafter"].device)
            arms.append(rb.Arm(kind, codes=codes, index=index, **common))
            continue
        inputs = training_inputs(args, source, selection, states, rows)
        if kind.endswith(":shuffled"):
            order = list(keys)
            random.Random(7).shuffle(order)
            donor = {k: order[(order.index(k) + 1) % len(order)] for k in keys}
            base_inputs = inputs

            def inputs(key, f=base_inputs, d=donor):  # noqa: E731
                return f(d[key])
        arms.append(rb.Arm(kind, inputs=inputs, **common))
    if arms:
        order = list(keys)
        random.Random(42).shuffle(order)
        rb.train_cuts(ctx["drafter"], states, rows, cuts, order, arms,
                      batch_size=args.batch_size, log=log, noise=False,
                      max_updates=args.overfit_max_updates)
    # Score every finished kind on the same 128 rows.
    drafter = ctx["drafter"]
    for kind in kinds:
        target = out / f"{kind}.json"
        if target.exists():
            continue
        arm = next((a for a in arms if a.name == kind), None)
        if arm is None:
            continue
        scores = []
        for key in keys:
            row, payload = rows[key], states.get(key)
            p, end = row["prompt_length"], len(row["input_ids"])
            if arm.generator is None:
                f = arm.factors()
            else:
                with torch.no_grad():
                    f = rb.single(arm.batch_factors([key], drafter.device), 0)
            c = hr.score(drafter, payload, row, f, end, p + cuts[key], end)
            scores.append({"key": key, "domain": row["domain"], **c, "tau": hr.tau(c)})
        start_scores = []
        for key in keys:
            row, payload = rows[key], states.get(key)
            p, end = row["prompt_length"], len(row["input_ids"])
            c = hr.score(drafter, payload, row, ctx["static"], end, p + cuts[key], end)
            start_scores.append({"key": key, **c})
        write_json(target, {"kind": kind, "updates": arm.progress,
                            "plateau": arm.done, "history": arm.history,
                            "dynamics": arm.extra, "scores": scores,
                            "tau": hr.mean_tau(scores),
                            "start_tau": hr.mean_tau(start_scores)})
        log(f"overfit {kind}: tau {hr.mean_tau(start_scores):.4f} -> "
            f"{hr.mean_tau(scores):.4f} after {arm.progress} updates")
    states.close()


# ---------------------------------------------------------------------- TTS


def stage_ttscal(args, selection, ctx):
    st, drafter = stores(args), ctx["drafter"]
    target = args.out / "tts" / "calibration.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(target.read_text()) if target.exists() else {"table": {}}
    rows = {k: st["eval"].row(k) for k in selection["calibration"]}
    payloads = ctx["extractor"].extract_many(list(rows.values()))
    for rank in [int(r) for r in args.tts_ranks.split(",")]:
        for lr in TTS_GRID:
            name = f"{rank}|{lr:g}"
            if name in state["table"]:
                continue
            total, seconds, rounds = {}, 0.0, 0
            for key, row in rows.items():
                result, n, s = rb.tts_walk(drafter, payloads[key], row, rank=rank, lr=lr,
                                           until=args.tts_calib_tokens,
                                           context=args.tts_context, seed=rank)
                hr.add_counts(total, hr.window_from_chunks(result, 0, 10**9))
                seconds += s
                rounds += n
            state["table"][name] = {"tau": hr.tau(total), "seconds": seconds,
                                    "rounds": rounds}
            write_json(target, state)
            rb.track({f"ttscal/r{rank}/lr": lr, f"ttscal/r{rank}/tau": hr.tau(total),
                      f"ttscal/r{rank}/seconds": seconds, f"ttscal/r{rank}/rounds": rounds})
            log(f"ttscal rank {rank} lr {lr:g}: tau {hr.tau(total):.4f} "
                f"({seconds:.0f}s, {rounds} rounds)")
        best = max((k for k in state["table"] if k.startswith(f"{rank}|")),
                   key=lambda k: state["table"][k]["tau"])
        state.setdefault("choice", {})[str(rank)] = {
            "lr": float(best.split("|")[1]),
            "edge": float(best.split("|")[1]) in (TTS_GRID[0], TTS_GRID[-1])}
        write_json(target, {**state, "rows": selection["calibration"],
                            "tokens": args.tts_calib_tokens,
                            "context": args.tts_context})


def interleaved(keys):
    """Round-robin over domains, so any prefix of the list is domain-balanced."""
    by_domain = {}
    for key in keys:
        by_domain.setdefault(key.split("-", 1)[0], []).append(key)
    columns = [by_domain[d] for d in sorted(by_domain)]
    return [c[i] for i in range(max(map(len, columns))) for c in columns if i < len(c)]


def stage_tts(args, selection, ctx):
    st, drafter = stores(args), ctx["drafter"]
    choice = json.loads((args.out / "tts" / "calibration.json").read_text())["choice"]
    keys = interleaved(selection["paired"])
    keys = keys[:args.tts_rows] if args.tts_rows else keys
    for rank in [int(r) for r in args.tts_ranks.split(",")]:
        lr = choice[str(rank)]["lr"]
        records = args.out / "tts" / f"r{rank}.records.jsonl"
        progress = args.out / "tts" / f"r{rank}.done.jsonl"
        done = set()
        if progress.exists():
            done = {json.loads(x)["key"] for x in progress.read_text().splitlines() if x}
        for key in [k for k in keys if k not in done]:
            row = st["eval"].row(key)
            payload = ctx["extractor"].extract_many([row])[key]
            cuts = [c for c in selection["eval_cuts"][key] if c <= args.tts_max_cut]
            result, n, seconds = rb.tts_walk(drafter, payload, row, rank=rank, lr=lr,
                                             until=max(cuts) + rb.WINDOW,
                                             context=args.tts_context, seed=rank)
            with records.open("a") as handle:
                for c in cuts:
                    counts = rb.tts_window(result, c)
                    if counts:
                        handle.write(json.dumps({
                            "key": key, "domain": row["domain"], "t": c,
                            "adapter": f"tts_r{rank}", "window": "score",
                            "set": "long-paired", **counts}) + "\n")
            with progress.open("a") as handle:
                handle.write(json.dumps({"key": key, "rounds": n, "seconds": seconds,
                                         "lr": lr, "cuts": cuts}) + "\n")
            rows_done = len(done) + 1
            done.add(key)
            rb.track({f"tts/r{rank}/rows": rows_done, f"tts/r{rank}/rounds": n,
                      f"tts/r{rank}/row_seconds": seconds,
                      f"tts/r{rank}/seconds_per_round": seconds / max(n, 1)})
            log(f"tts r{rank} {key}: {n} rounds, {seconds:.0f}s")


# --------------------------------------------------------------------- main

GPU_FREE = {"features": stage_features}
STAGES = {"lastfeat": stage_lastfeat, "train": stage_train, "routers": stage_routers,
          "eval": stage_eval,
          "oracle": stage_oracle, "rep": stage_rep, "overfit": stage_overfit,
          "ttscal": stage_ttscal, "tts": stage_tts}


def start_tracking(args, stages):
    """A wandb run for this job when WANDB_API_KEY is set; metrics go through rb.track."""
    if not os.environ.get("WANDB_API_KEY"):
        log("wandb: WANDB_API_KEY not set, metrics are not logged to wandb")
        return None
    try:
        import subprocess  # noqa: PLC0415

        import wandb  # noqa: PLC0415

        job = os.environ.get("RB_JOB") or "+".join(stages)
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                             text=True, check=False).stdout.strip()
        config = {k: str(v) if isinstance(v, Path) else v
                  for k, v in vars(args).items() if not k.startswith("_")}
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "eagle3-refresh-bench"),
                         entity=os.environ.get("WANDB_ENTITY") or None,
                         group="eagle3-refresh-bench", job_type=job,
                         name=f"{job}-{time.strftime('%m%d-%H%M')}",
                         config={**config, "git_sha": sha, "job": job,
                                 "hf_job_id": os.environ.get("JOB_ID", "")})
        run.define_metric("train/update")
        run.define_metric("train/*", step_metric="train/update")
        rb.set_tracker(run.log)
        log(f"wandb: logging to {run.url}")
        return run
    except Exception as error:  # noqa: BLE001
        log(f"wandb: not logging ({error})")
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", type=Path, default=Path("/content/rb-local"))
    parser.add_argument("--stages", required=True)
    parser.add_argument("--revision", default=THINK_REVISION,
                        help="pinned revision of the thinking release")
    parser.add_argument("--train-per-domain", type=int, default=TRAIN_PER_DOMAIN)
    parser.add_argument("--train-rows", type=int, default=0,
                        help="subsample the training cut rows (0 = all)")
    parser.add_argument("--arms", default="f3,last,ub512,ub1024,ub2048")
    parser.add_argument("--train-max-updates", type=int, default=0,
                        help="stop every arm at this many updates (0 = one epoch); "
                             "arms train in lockstep, so all stop together")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dynamics-every", type=int, default=25)
    parser.add_argument("--eval-arms", default="f1,f2,f3")
    parser.add_argument("--eval-sets", default="long,short")
    parser.add_argument("--eval-rows", default="all", choices=("all", "paired"))
    parser.add_argument("--overfit-kinds",
                        default="last,ub512,ub1024,ub2048,codes,static")
    parser.add_argument("--overfit-max-updates", type=int, default=3000)
    parser.add_argument("--tts-ranks", default="16,32,64,128")
    parser.add_argument("--tts-context", type=int, default=2048)
    parser.add_argument("--tts-calib-tokens", type=int, default=2048)
    parser.add_argument("--tts-rows", type=int, default=0)
    parser.add_argument("--tts-max-cut", type=int, default=16384)
    parser.add_argument("--ub-max-length", type=int, default=0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    parser.add_argument("--max-model-len", type=int, default=EVAL_MAX_LEN + 1)
    parser.add_argument("--ram-gib", type=float, default=160.0)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.local.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    stages = args.stages.split(",")
    tracking = start_tracking(args, stages)
    try:
        return run_stages(args, stages)
    finally:
        rb.set_tracker(None)
        if tracking is not None:
            tracking.finish()


def run_stages(args, stages):
    selection = stage_prepare(args)
    for stage in [s for s in stages if s in GPU_FREE]:
        log(f"stage {stage}: start")
        GPU_FREE[stage](args, selection)
        log(f"stage {stage}: done")
    rest = [s for s in stages if s in STAGES]
    if not rest:
        return 0
    target_path, drafter_path = base.models()
    with base.Extractor(args, target_path) as extractor:
        # Expandable segments for this process only: vLLM's hidden-states connector
        # refuses them, so they cannot go in the environment it inherits.
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")  # noqa: SLF001
        drafter = base.drafter_for(target_path, drafter_path)
        static = hr.load_static_factors(base.r01_checkpoint(args.out), drafter.paths)
        static = {n: tuple(t.to(drafter.device) for t in p) for n, p in static.items()}
        # Logits and targets only on the loss span: the loss reads nothing else.
        drafter.model.sparse_logits = True
        ctx = {"extractor": extractor, "drafter": drafter, "static": static}
        for stage in rest:
            log(f"stage {stage}: start")
            STAGES[stage](args, selection, ctx)
            log(f"stage {stage}: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
