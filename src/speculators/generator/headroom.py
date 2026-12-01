"""Offline adapter headroom along a response (plan O1) and capacity probes (O2-O4).

Everything is teacher-forced and offline. Target hidden states are extracted
once per row from the vLLM extractor; every adapter is scored by the frozen
EAGLE3 drafter's own per-depth agreement on a *window* of the response, which
is a loss-mask restriction of the ordinary training forward (the drafter
still reads the whole prefix, as it does when serving).

Acceptance measure. ``full_acc_k`` from the drafter is cumulative: the share of
window positions whose first k+1 draft tokens are all correct (prev_correct is
AND-ed across TTT steps). The expected accepted length per verification step,
bonus token included, is therefore ``tau = 1 + a0 + a1 + a2``. The next-arms
readout's ``1 + a0 + a0*a1 + a0*a1*a2`` treats a_k as conditional; it is kept
as ``tau_readout`` only for comparison with earlier tables.

Adapter families (LoRA scale alpha/rank is applied inside AdapterLinear):

* ``full``: A [r, in] and B [out, r] per module, both trainable from a start.
* ``core``: frozen start factors, trainable M [r, r]: A_eff = (I + M) A, so
  dW = B (I + M) A (the M1 design; M = 0 is exactly the start adapter).
"""

import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.func import functional_call

from speculators.generator.model import factor_parameters, install_adapters
from speculators.models.attention import FLEX_ATTENTION_BLOCK_SIZE
from speculators.models.eagle3.data import shift_batch
from speculators.train.data import CollateFn

DOMAINS = ("math", "code", "stem", "chat")
DEPTHS = 3


# --------------------------------------------------------------------------- rows


def response_length(row):
    return len(row["input_ids"]) - row["prompt_length"]


def load_release_rows(repo, release, revision, *, subsets, splits=("train", "validation"),
                      token=None):
    """Rows of the given subsets for every domain, with stable keys.

    ``revision`` pins the dataset; each domain's data.json then pins every
    parquet's own revision and sha256, which are verified here.
    """
    import hashlib  # noqa: PLC0415

    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    rows = []
    for domain in DOMAINS:
        record = json.loads(Path(hf_hub_download(
            repo, f"releases/{release}/{domain}/data.json", repo_type="dataset",
            revision=revision, token=token)).read_text())
        for artifact in record["artifacts"]:
            subset = artifact["path"].split("/")[-2]
            split = Path(artifact["path"]).stem
            if int(subset.rsplit("-", 1)[1]) not in subsets or split not in splits:
                continue
            path = Path(hf_hub_download(repo, artifact["path"], repo_type="dataset",
                                        revision=artifact["revision"], token=token))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != artifact["sha256"]:
                raise ValueError(f"Checksum mismatch for {artifact['path']}")
            table = pq.read_table(path, columns=[
                "input_ids", "loss_mask", "prompt_length", "metadata", "primary_id"])
            for position, item in enumerate(table.to_pylist()):
                rows.append({
                    "key": f"{subset}/{split}/{position}",
                    "domain": domain,
                    "primary_id": item["primary_id"],
                    "finish_reason": item["metadata"]["finish_reason"],
                    "input_ids": list(item["input_ids"]),
                    "loss_mask": list(item["loss_mask"]),
                    "prompt_length": int(item["prompt_length"]),
                })
    return rows


def cuts_for(length, cuts, window):
    return [t for t in cuts if t + window <= length]


def select_rows(rows, rules, *, seed, exclude=()):
    """Deterministic selection. ``rules``: list of (domain, count, min_response).

    Only finished responses (finish_reason == "stop") are eligible: rows cut at
    the generation cap often end in repetition loops, which would inflate every
    within-response adapter.
    """
    taken = set(exclude)
    chosen = []
    for domain, count, minimum in rules:
        pool = sorted(
            (r for r in rows if r["domain"] == domain and r["finish_reason"] == "stop"
             and response_length(r) >= minimum and r["key"] not in taken),
            key=lambda r: r["key"])
        if len(pool) < count:
            raise ValueError(f"{domain}: {len(pool)} rows >= {minimum}, need {count}")
        picked = random.Random(f"{seed}/{domain}/{minimum}").sample(pool, count)
        for row in sorted(picked, key=lambda r: r["key"]):
            taken.add(row["key"])
            chosen.append(row)
    return chosen


# ------------------------------------------------------------------ hidden states


class StateExtractor:
    """Target hidden states of whole rows from a running vLLM extractor."""

    def __init__(self, endpoint, model, shared_dir, *, layers, timeout=600.0):
        import openai  # noqa: PLC0415

        self.client = openai.OpenAI(base_url=endpoint, api_key="EMPTY", max_retries=0)
        self.model, self.layers, self.timeout = model, layers, timeout
        self.root = Path(shared_dir).resolve()

    def extract(self, input_ids):
        from safetensors.torch import load  # noqa: PLC0415

        from speculators.data_generation.offline import (  # noqa: PLC0415
            check_hidden_states,
        )
        from speculators.data_generation.vllm_client import (  # noqa: PLC0415
            generate_hidden_states,
            wait_for_lock,
        )

        handle = Path(generate_hidden_states(
            self.client, self.model, {"input_ids": list(input_ids)},
            timeout=self.timeout, max_retries=3)).resolve()
        try:
            if not handle.is_relative_to(self.root):
                raise ValueError("vLLM returned a file outside the shared directory")
            lock = Path(str(handle) + ".lock")
            if lock.exists():
                wait_for_lock(str(lock), timeout=self.timeout)
            payload = load(handle.read_bytes())
        finally:
            handle.unlink(missing_ok=True)
        check_hidden_states(payload, list(input_ids))
        states = payload["hidden_states"]
        if states.ndim != 3 or states.shape[1] != self.layers:  # noqa: PLR2004
            raise ValueError(f"Unexpected hidden-state shape {tuple(states.shape)}")
        return {"token_ids": payload["token_ids"], "hidden_states": states}

    def extract_many(self, rows, workers=16, store=None):
        store = {} if store is None else store
        todo = [r for r in rows if r["key"] not in store]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row, payload in zip(
                todo, pool.map(lambda r: self.extract(r["input_ids"]), todo),
                strict=True,
            ):
                store[row["key"]] = payload
        return store


class StreamingStates:
    """Bounded prefetching RAM cache for training passes over many rows."""

    def __init__(self, extractor, rows_by_key, *, capacity_gib=40.0, workers=16):
        self.extractor, self.rows = extractor, rows_by_key
        self.limit = capacity_gib * 2**30
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.cache, self.futures, self.bytes = {}, {}, 0
        self.order = []

    def prefetch(self, keys):
        for key in keys:
            if key not in self.cache and key not in self.futures:
                self.futures[key] = self.pool.submit(
                    self.extractor.extract, self.rows[key]["input_ids"])

    def get(self, key):
        if key in self.cache:
            return self.cache[key]
        self.prefetch([key])
        payload = self.futures.pop(key).result()
        size = payload["hidden_states"].numel() * 2
        while self.order and self.bytes + size > self.limit:
            old = self.order.pop(0)
            self.bytes -= self.cache.pop(old)["hidden_states"].numel() * 2
        self.cache[key] = payload
        self.order.append(key)
        self.bytes += size
        return payload

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


# ------------------------------------------------------------------------ drafter


class Drafter:
    """Frozen EAGLE3 drafter with substitutable LoRA factors (q/k/v/o)."""

    def __init__(self, target_path, drafter_path, *, modules, rank, alpha, dropout,
                 attn_impl, ttt_steps, ttt_decay, loss_fn, layer_ids, device,
                 dtype=torch.bfloat16, noise_std=0.0):
        from speculators.convert.entrypoints import (  # noqa: PLC0415
            maybe_convert_external_checkpoint,
        )
        from speculators.losses import resolve_loss_config  # noqa: PLC0415
        from speculators.model import SpeculatorModel  # noqa: PLC0415

        self.device, self.dtype, self.noise_std = torch.device(device), dtype, noise_std
        source = maybe_convert_external_checkpoint(drafter_path, verifier=target_path)
        config = SpeculatorModel.config_class.from_pretrained(source)
        config.speculators_config.verifier.name_or_path = target_path
        config.transformer_layer_config._attn_implementation = attn_impl  # noqa: SLF001
        self.model = SpeculatorModel.from_pretrained(source, config=config, dtype=dtype)
        if list(self.model.target_layer_ids) != list(layer_ids[:-1]):
            raise ValueError("Drafter and extracted target layers differ")
        self.model.to(self.device).requires_grad_(False).eval()
        self.paths = install_adapters(self.model, rank, alpha, dropout,
                                      target_modules=modules)
        self.shapes = {
            name: (self.model.get_submodule(p).base.in_features,
                   self.model.get_submodule(p).base.out_features)
            for name, p in self.paths.items()
        }
        self.rank = rank
        self.block = FLEX_ATTENTION_BLOCK_SIZE if attn_impl == "simple_flex_attention" \
            else 1
        self.kwargs = {"ttt_steps": ttt_steps, "ttt_step_loss_decay": ttt_decay,
                       "loss_config": resolve_loss_config(loss_fn)}
        forward = type(self.model).forward
        forward = getattr(forward, "_torchdynamo_orig_callable", forward)
        self.model.forward = torch.compiler.disable(
            forward.__get__(self.model), recursive=False)

    def train(self, mode=True):
        """Adapter dropout follows the drafter's train/eval mode."""
        self.model.train(mode)

    def batch(self, items, *, noise=False):
        """``items``: (payload, row, end, lo, hi) with absolute token positions.

        The sequence is truncated to ``end`` tokens; the loss mask keeps the
        row's response mask on [lo, hi) only.
        """
        samples = []
        for payload, row, end, lo, hi in items:
            ids = payload["token_ids"][:end]
            states = payload["hidden_states"][:end]
            full = torch.tensor(row["loss_mask"][:end], dtype=torch.bool)
            mask = torch.zeros_like(full)
            mask[lo:hi] = full[lo:hi]
            samples.append(shift_batch({
                "input_ids": ids,
                "hidden_states": states[:, :-1].flatten(1),
                "verifier_last_hidden_states": states[:, -1],
                "loss_mask": mask,
                "lengths": torch.tensor([len(ids)]),
                "position_ids": torch.arange(len(ids)),
            }))
        total = sum(len(s["input_ids"]) for s in samples)
        total = (total + self.block - 1) // self.block * self.block
        width = samples[0]["verifier_last_hidden_states"].shape[-1]
        batch = CollateFn(total, width, dtype=self.dtype)(samples)
        batch = {k: v.to(self.device) for k, v in batch.items()
                 if isinstance(v, torch.Tensor)}
        if noise and self.noise_std:
            x = batch["hidden_states"]
            batch["hidden_states"] = x + 2 * (torch.rand_like(x) - 0.5) * self.noise_std
        return batch

    def forward(self, batch, factors):
        with torch.autocast(self.device.type, dtype=self.dtype,
                            enabled=self.dtype != torch.float32):
            kwargs = {**batch, **self.kwargs}
            _, loss, metrics = functional_call(
                self.model, factor_parameters(self.paths, factors), (), kwargs)
        return loss, metrics


def counts(metrics):
    keys = [f"{kind}_{d}_{part}" for kind in ("full_acc", "cond_acc")
            for d in range(DEPTHS) for part in ("sum", "total")]
    values = torch.stack([metrics[k].float() for k in keys]).tolist()
    return dict(zip(keys, values, strict=True))


def add_counts(total, other):
    for key, value in other.items():
        total[key] = total.get(key, 0.0) + value
    return total


def tau(c):
    """Expected accepted length incl. bonus token: 1 + sum of cumulative a_k."""
    acc = [c[f"full_acc_{d}_sum"] / max(c[f"full_acc_{d}_total"], 1.0)
           for d in range(DEPTHS)]
    return 1.0 + sum(acc)


def tau_readout(c):
    acc = [c[f"full_acc_{d}_sum"] / max(c[f"full_acc_{d}_total"], 1.0)
           for d in range(DEPTHS)]
    return 1.0 + acc[0] + acc[0] * acc[1] + acc[0] * acc[1] * acc[2]


# ---------------------------------------------------------------------- adapters


def load_static_factors(checkpoint, paths):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = state.get("model", state)
    return {name: (model[f"{p}.a"].float(), model[f"{p}.b"].float())
            for name, p in paths.items()}


class AdapterFit:
    """Trainable adapter of one family, starting from ``start`` factors."""

    def __init__(self, start, family, device, *, lr, weight_decay=0.0):
        self.family = family
        self.start = {n: (a.to(device), b.to(device)) for n, (a, b) in start.items()}
        if family == "full":
            self.params = {n: (a.clone().requires_grad_(True), b.clone().requires_grad_(True))
                           for n, (a, b) in self.start.items()}
            flat = [t for pair in self.params.values() for t in pair]
        elif family == "core":
            self.params = {n: torch.zeros(a.shape[0], a.shape[0], device=device,
                                          requires_grad=True)
                           for n, (a, _) in self.start.items()}
            flat = list(self.params.values())
        else:
            raise ValueError(f"Unknown adapter family {family}")
        self.optimizer = torch.optim.AdamW(flat, lr=lr, weight_decay=weight_decay)

    def factors(self):
        if self.family == "full":
            return self.params
        return {n: (a + self.params[n] @ a, b) for n, (a, b) in self.start.items()}

    def step(self, drafter, batch, clip=0.85):
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = drafter.forward(batch, self.factors())
        if not torch.isfinite(loss):
            raise ValueError("Non-finite oracle loss")
        loss.backward()
        params = [p for g in self.optimizer.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, clip)
        self.optimizer.step()
        return float(loss.detach()), metrics

    def detached(self):
        return {n: tuple(t.detach() for t in pair) for n, pair in self.factors().items()}


@torch.no_grad()
def score(drafter, payload, row, factors, end, lo, hi):
    if hi <= lo:
        return None
    _, metrics = drafter.forward(drafter.batch([(payload, row, end, lo, hi)]), factors)
    return counts(metrics)


def fit(drafter, payload, row, start, family, *, end, lo, hi, steps, lr):
    """Fit one adapter on the response window [lo, hi) of one row."""
    adapter = AdapterFit(start, family, drafter.device, lr=lr)
    batch = drafter.batch([(payload, row, end, lo, hi)])
    for _ in range(steps):
        adapter.step(drafter, batch)
    return adapter.detached()


def sequential(drafter, payload, row, start, family, *, chunk, lr, steps_per_chunk=1):
    """TTS-style online adapter: score each chunk, then step on it.

    Returns per-chunk counts keyed by the chunk's response offset. The adapter
    is reset per response (TTS's per-request setting).
    """
    p = row["prompt_length"]
    length = response_length(row)
    adapter = AdapterFit(start, family, drafter.device, lr=lr)
    result = {}
    for offset in range(0, length, chunk):
        lo, hi = p + offset, min(p + offset + chunk, p + length)
        result[offset] = score(drafter, payload, row, adapter.detached(), hi, lo, hi)
        if hi - lo < 2:  # noqa: PLR2004
            continue
        batch = drafter.batch([(payload, row, hi, lo, hi)])
        for _ in range(steps_per_chunk):
            adapter.step(drafter, batch)
    return result


def window_from_chunks(chunks, lo, hi):
    total = {}
    for offset, value in chunks.items():
        if lo <= offset < hi and value is not None:
            add_counts(total, value)
    return total or None


# ------------------------------------------------------------------ O1 per row


def o1_row(drafter, payload, row, *, static, domain_adapter, cuts, window, steps,
           lrs, chunk):
    """All O1 adapters for one row. Returns a list of JSON-able records."""
    p = row["prompt_length"]
    length = response_length(row)
    records = []

    def record(t, adapter, which, c, **extra):
        if c is not None:
            records.append({"key": row["key"], "domain": row["domain"], "t": t,
                            "adapter": adapter, "window": which, **extra, **c})

    base = {n: (a, torch.zeros_like(b)) for n, (a, b) in static.items()}
    tts ={family: sequential(drafter, payload, row, static, family, chunk=chunk,
                              lr=lrs[f"tts_{family}"])
           for family in ("full", "core")}
    for t in cuts:
        lo, hi = p + t, p + t + window
        nxt_hi = min(p + t + 2 * window, p + length)
        for name, factors in (("base", base), ("static", static),
                              ("domain", domain_adapter)):
            record(t, name, "score", score(drafter, payload, row, factors, hi, lo, hi))
            record(t, name, "next",
                   score(drafter, payload, row, factors, nxt_hi, hi, nxt_hi))
        for family in ("full", "core"):
            record(t, f"tts_{family}", "score",
                   window_from_chunks(tts[family], t, t + window))
            if t > 0:
                adapter = fit(drafter, payload, row, static, family, end=lo, lo=p,
                              hi=lo, steps=steps["prefix"], lr=lrs[f"prefix_{family}"])
                record(t, f"prefix_{family}", "score",
                       score(drafter, payload, row, adapter, hi, lo, hi))
            adapter = fit(drafter, payload, row, static, family, end=hi, lo=lo, hi=hi,
                          steps=steps["hindsight"], lr=lrs[f"hindsight_{family}"])
            record(t, f"hindsight_{family}", "score",
                   score(drafter, payload, row, adapter, hi, lo, hi))
            record(t, f"hindsight_{family}", "next",
                   score(drafter, payload, row, adapter, nxt_hi, hi, nxt_hi))
    return records


def calibrate(drafter, items, static, *, window, grid, checkpoints, chunk):
    """Choose lr per (mode, family) on calibration rows (never reported).

    prefix: fit on [0, t), scored on the next window (t = 512 and 1024);
    hindsight: fit on the window, scored on the same window; tts: per-chunk
    online score over the whole response. Returns {(mode,family,lr,steps): tau}.
    """
    table = {}
    for payload, row in items:
        p, length = row["prompt_length"], response_length(row)
        for t in (512, 1024):  # unadapted start on the same windows: the baseline
            if t + window <= length:
                key = ("static", "start", 0, 0)
                table.setdefault(key, {})
                add_counts(table[key], score(drafter, payload, row, static,
                                             p + t + window, p + t, p + t + window))
        for family, lrs in grid.items():
            for lr in lrs:
                chunks = sequential(drafter, payload, row, static, family, chunk=chunk,
                                    lr=lr)
                total = window_from_chunks(chunks, 0, length)
                key = ("tts", family, lr, 0)
                table.setdefault(key, {})
                add_counts(table[key], total)
                for t in (512, 1024):
                    if t + window > length:
                        continue
                    lo, hi = p + t, p + t + window
                    for mode, (end, a, b) in (("prefix", (lo, p, lo)),
                                              ("hindsight", (hi, lo, hi))):
                        adapter = AdapterFit(static, family, drafter.device, lr=lr)
                        batch = drafter.batch([(payload, row, end, a, b)])
                        done = 0
                        for target in checkpoints:
                            while done < target:
                                adapter.step(drafter, batch)
                                done += 1
                            key = (mode, family, lr, target)
                            table.setdefault(key, {})
                            add_counts(table[key], score(drafter, payload, row,
                                                         adapter.detached(), hi, lo, hi))
    return {"|".join(map(str, k)): tau(v) for k, v in table.items()}


# --------------------------------------------------------------- domain LoRAs


def cohorts(keys, rng, low=1, high=8):
    keys = list(keys)
    rng.shuffle(keys)
    out, i = [], 0
    while i < len(keys):
        size = rng.randint(low, high)
        out.append(keys[i:i + size])
        i += size
    return out


def pack(keys, rows, budget):
    chunks, current, size = [], [], 0
    for key in keys:
        n = len(rows[key]["input_ids"]) - 1
        if current and size + n > budget:
            chunks.append(current)
            current, size = [], 0
        current.append(key)
        size += n
    if current:
        chunks.append(current)
    return chunks


def train_static(drafter, states, rows, keys, start, *, updates, lr, seed,
                 episodes_per_update=4, budget=8192, warmup=20, weight_decay=0.01,
                 log=print, clip=0.85, optimizer_state=None, cohort_high=8):
    """Continue a static LoRA on ``keys`` with the next-arms recipe.

    Same loss, noise, dropout, clip and episode structure as the R-run trainer
    (episodes of 1-8 rows, 4 per update, token-weighted within an episode).
    """
    params = {n: (a.clone().to(drafter.device).requires_grad_(True),
                  b.clone().to(drafter.device).requires_grad_(True))
              for n, (a, b) in start.items()}
    flat = [t for pair in params.values() for t in pair]
    optimizer = torch.optim.AdamW(flat, lr=lr, weight_decay=weight_decay)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    rng = random.Random(seed)
    schedule = []
    while len(schedule) < updates * episodes_per_update:
        schedule.extend(cohorts(keys, rng, high=cohort_high))
    drafter.train(True)
    started = time.perf_counter()
    history = []
    for update in range(updates):
        for group in optimizer.param_groups:
            group["lr"] = lr * min(1.0, (update + 1) / max(warmup, 1))
        episodes = schedule[update * episodes_per_update:(update + 1) * episodes_per_update]
        upcoming = [k for e in schedule[(update + 1) * episodes_per_update:
                                         (update + 3) * episodes_per_update] for k in e]
        states.prefetch([k for e in episodes for k in e] + upcoming)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for episode in episodes:
            total = sum(sum(rows[k]["loss_mask"][1:]) for k in episode)
            value = 0.0
            for chunk in pack(episode, rows, budget):
                items = [(states.get(k), rows[k], len(rows[k]["input_ids"]), 0,
                          len(rows[k]["input_ids"])) for k in chunk]
                batch = drafter.batch(items, noise=True)
                loss, _ = drafter.forward(batch, params)
                weight = float(batch["loss_mask"].sum()) / max(total, 1)
                (loss * weight / len(episodes)).backward()
                value += float(loss) * weight
            losses.append(value)
        torch.nn.utils.clip_grad_norm_(flat, clip)
        optimizer.step()
        history.append(sum(losses) / len(losses))
        if update == 0 or (update + 1) % 25 == 0:
            log(f"update {update + 1}/{updates} loss={history[-1]:.4f} "
                f"elapsed={time.perf_counter() - started:.0f}s")
    drafter.train(False)
    return {n: tuple(t.detach() for t in pair) for n, pair in params.items()}, history


# --------------------------------------------------------- O2/O3/O4 capacity


class FreeCodes(torch.nn.Module):
    """DeepSDF-style auto-decoder codes (O2): one learned condition per sample."""

    def __init__(self, count, dim, std=0.01):
        super().__init__()
        self.codes = torch.nn.Parameter(torch.randn(count, dim) * std)

    def forward(self, index):
        return self.codes[index]


def memorise(drafter, payloads, rows, keys, *, kind, generator=None, codes=None,
             start=None, updates, batch_size, lr, seed, summaries=None, pairing=None,
             warmup=20, log=print, clip=0.85, weight_decay=0.0, eval_every=0,
             evaluate_fn=None):
    """Fit N samples, each with its own adapter (O2 codes / O3-O4 generator) or a
    single shared static LoRA (baseline). Dropout/noise off: this measures what
    the parameterization can store, not generalization.

    ``pairing`` maps a sample position to the position whose prompt summary
    conditions it (O4 shuffled control); identity when None.
    """
    count = len(keys)
    if kind == "static":
        params = {n: (a.clone().to(drafter.device).requires_grad_(True),
                      b.clone().to(drafter.device).requires_grad_(True))
                  for n, (a, b) in start.items()}
        flat = [t for pair in params.values() for t in pair]
    else:
        flat = [p for p in generator.parameters() if p.requires_grad]
        if kind == "codes":
            flat += list(codes.parameters())
    optimizer = torch.optim.AdamW(flat, lr=lr, weight_decay=weight_decay)
    rng = random.Random(seed)
    order = []
    history = []
    started = time.perf_counter()
    drafter.train(False)
    for update in range(updates):
        for group in optimizer.param_groups:
            group["lr"] = lr * min(1.0, (update + 1) / max(warmup, 1))
        while len(order) < batch_size:
            block = list(range(count))
            rng.shuffle(block)
            order.extend(block)
        chosen, order = order[:batch_size], order[batch_size:]
        optimizer.zero_grad(set_to_none=True)
        value = 0.0
        if kind == "static":
            for chunk in pack([keys[i] for i in chosen], rows, 8192):
                items = [(payloads[k], rows[k], len(rows[k]["input_ids"]), 0,
                          len(rows[k]["input_ids"])) for k in chunk]
                batch = drafter.batch(items)
                loss, _ = drafter.forward(batch, params)
                (loss * len(chunk) / batch_size).backward()
                value += float(loss) * len(chunk) / batch_size
        else:
            generator.train()
            factors = sample_factors(generator, chosen, kind=kind, codes=codes,
                                     summaries=summaries, pairing=pairing)
            leaves = {n: tuple(v.detach().requires_grad_(True) for v in pair)
                      for n, pair in factors.items()}
            for position, i in enumerate(chosen):
                key = keys[i]
                batch = drafter.batch([(payloads[key], rows[key],
                                        len(rows[key]["input_ids"]), 0,
                                        len(rows[key]["input_ids"]))])
                loss, _ = drafter.forward(
                    batch, {n: tuple(v[position] for v in pair)
                            for n, pair in leaves.items()})
                (loss / batch_size).backward()
                value += float(loss) / batch_size
            values = [v for pair in factors.values() for v in pair]
            grads = [leaf.grad for pair in leaves.values() for leaf in pair]
            kept = [(v, g) for v, g in zip(values, grads, strict=True)
                    if g is not None and v.requires_grad]
            torch.autograd.backward([v for v, _ in kept], [g for _, g in kept])
        torch.nn.utils.clip_grad_norm_(flat, clip)
        optimizer.step()
        history.append(value)
        if update == 0 or (update + 1) % 25 == 0:
            log(f"{kind} update {update + 1}/{updates} loss={value:.4f} "
                f"elapsed={time.perf_counter() - started:.0f}s")
        if eval_every and evaluate_fn is not None and (update + 1) % eval_every == 0:
            evaluate_fn(update + 1)
    if kind == "static":
        return {n: tuple(t.detach() for t in pair) for n, pair in params.items()}, history
    return None, history


def sample_factors(generator, positions, *, kind, codes=None, summaries=None,
                   pairing=None):
    """Batched per-sample factors {name: (A [n,r,in], B [n,out,r])}."""
    if kind == "codes":
        condition = codes(torch.as_tensor(positions, device=codes.codes.device))
        return generator.decode_factors(condition)
    source = [pairing[i] if pairing is not None else i for i in positions]
    contexts = [(summaries["last"][i:i + 1], summaries["lengths"][i:i + 1])
                for i in source]
    return generator.forward_cohorts(contexts)


@torch.no_grad()
def per_sample_scores(drafter, payloads, rows, keys, *, factors_fn):
    """Full-response counts per sample under ``factors_fn(position)``."""
    drafter.train(False)
    out = []
    for position, key in enumerate(keys):
        row = rows[key]
        end = len(row["input_ids"])
        _, metrics = drafter.forward(
            drafter.batch([(payloads[key], row, end, 0, end)]), factors_fn(position))
        c = counts(metrics)
        out.append({"key": key, "domain": row["domain"], **c, "tau": tau(c)})
    return out


def summary_tensor(payloads, rows, keys, device):
    """Last-prompt-token target states (3 aux layers), as the generator reads them."""
    values, lengths = [], []
    for key in keys:
        states = payloads[key]["hidden_states"]
        p = rows[key]["prompt_length"]
        values.append(states[p - 1, :-1].flatten().float())
        lengths.append(p)
    return {"last": torch.stack(values).to(device),
            "lengths": torch.tensor(lengths, device=device)}


def mean_tau(records):
    total = {}
    for r in records:
        add_counts(total, {k: v for k, v in r.items() if k.endswith(("_sum", "_total"))})
    return tau(total) if total else math.nan


# ------------------------------------------------------------ refresh generator


def cut_summary(payload, row, t, *, prefix=True):
    """What a generator reads at cut t (in response tokens).

    prefix=True: the target states of the last committed token, i.e. the
    prompt plus response[0, t) (the refresh generator); prefix=False: always
    the last prompt token (a prompt-only generator). Returns (vector, length).
    """
    p = row["prompt_length"]
    position = p + t - 1 if prefix else p - 1
    vector = payload["hidden_states"][position, :-1].flatten().float()
    return vector, (p + t if prefix else p)


def sample_cut(row, rng, *, granularity=128, p_zero=0.25, min_scored=64):
    """Cut t: 0 with probability p_zero, else a multiple of ``granularity``
    that leaves at least ``min_scored`` response tokens to score."""
    top = (response_length(row) - min_scored) // granularity
    if top < 1 or rng.random() < p_zero:
        return 0
    return granularity * rng.randint(1, top)


def generator_factors(generator, summaries):
    """Per-sample factors from singleton contexts [(vector, length)]."""
    device = next(generator.parameters()).device
    contexts = [(v.unsqueeze(0).to(device), torch.tensor([n], device=device))
                for v, n in summaries]
    return generator.forward_cohorts(contexts)


def domain_mean_factors(factor_list):
    """One adapter whose dW is the mean of the given adapters' dW.

    sum_i B_i (A_i / n) is a rank-sum(r_i) LoRA: concatenate A_i / n along the
    rank axis and B_i along theirs. AdapterLinear's alpha/r scale is fixed, so
    the result is exact for any mix of static, core and dynamic parts.
    """
    n = len(factor_list)
    return {name: (torch.cat([f[name][0] / n for f in factor_list], dim=-2),
                   torch.cat([f[name][1] for f in factor_list], dim=-1))
            for name in factor_list[0]}


def vicreg_terms(condition, target_std=1.0, eps=1e-4):
    """VICReg variance (hinge on per-dimension std) + covariance (off-diagonal)."""
    c = condition.float()
    std = torch.sqrt(c.var(dim=0) + eps)
    variance = torch.relu(target_std - std).mean()
    centred = c - c.mean(dim=0)
    cov = centred.T @ centred / max(len(c) - 1, 1)
    off = cov - torch.diag(torch.diagonal(cov))
    return variance + off.pow(2).sum() / c.shape[1]


class CaptureCondition:
    """Records the generator's condition vectors (before dropout/null)."""

    def __init__(self, generator):
        self.generator, self.value = generator, None

    def __enter__(self):
        self.handle = self.generator.condition.register_forward_hook(
            lambda _m, _i, out: setattr(self, "value", out))
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def _refresh_pass(drafter, generator, rows, chosen, payloads, *, prefix, window,
                  batch_size, vicreg=0.0, advantage=0.0, margin=0.01):
    """One forward/backward of the refresh objective; returns the mean loss.

    vicreg: weight of a VICReg term on the batch's condition vectors (M3).
    advantage: extra weight on samples whose own adapter does not beat the
    in-batch mean adapter of its domain by ``margin`` (M4; the comparison is
    computed without gradient).
    """
    with CaptureCondition(generator) as capture:
        factors = generator_factors(generator, [
            cut_summary(payload, rows[k], t, prefix=prefix)
            for payload, (k, t) in zip(payloads, chosen, strict=True)])
    leaves = {n: tuple(v.detach().requires_grad_(True) for v in pair)
              for n, pair in factors.items()}
    own = [{n: tuple(v[i] for v in pair) for n, pair in leaves.items()}
           for i in range(len(chosen))]
    means = {}
    if advantage:
        groups = {}
        for i, (key, _) in enumerate(chosen):
            groups.setdefault(rows[key]["domain"], []).append(i)
        with torch.no_grad():
            for domain, members in groups.items():
                if len(members) > 1:
                    means[domain] = domain_mean_factors(
                        [{n: tuple(v.detach() for v in own[i][n]) for n in own[i]}
                         for i in members])
    value = 0.0
    for position, (payload, (key, t)) in enumerate(zip(payloads, chosen, strict=True)):
        row = rows[key]
        p = row["prompt_length"]
        end = min(p + t + window, len(row["input_ids"]))
        batch = drafter.batch([(payload, row, end, p + t, end)], noise=True)
        loss, _ = drafter.forward(batch, own[position])
        weight = 1.0
        if row["domain"] in means:
            with torch.no_grad():
                reference, _ = drafter.forward(batch, means[row["domain"]])
            if float(loss.detach()) > float(reference) - margin:
                weight += advantage
        (loss * weight / batch_size).backward()
        value += float(loss.detach()) / batch_size
    kept = [(v, leaf.grad) for n, pair in factors.items()
            for v, leaf in zip(pair, leaves[n], strict=True)
            if leaf.grad is not None and v.requires_grad]
    tensors, grads = [v for v, _ in kept], [g for _, g in kept]
    if vicreg and capture.value is not None and len(chosen) > 1:
        term = vicreg * vicreg_terms(capture.value)
        tensors.append(term)
        grads.append(torch.ones_like(term))
    torch.autograd.backward(tensors, grads)
    return value


def train_refresh(drafter, states, rows, keys, generator, *, prefix, updates,
                  batch_size, lr, seed, window, granularity=128, p_zero=0.25,
                  warmup=100, weight_decay=0.01, clip=0.85, log=print,
                  checkpoint=None, checkpoint_every=250, reader_steps=0,
                  reader_until=0, vicreg=0.0, advantage=0.0):
    """Train a generator whose adapter is used on [t, t + window) after reading
    the prompt (and, with ``prefix``, response[0, t)). Same drafter loss, noise
    and dropout as the R-run trainer; one adapter per sample (singleton
    conditioning). Resumable from ``checkpoint``.

    reader_steps / reader_until (M2): for the first ``reader_until`` updates,
    take ``reader_steps`` extra steps on the same batch that update only the
    reading side (encoder + condition) before each joint step.
    """
    from speculators.generator.compact import component_groups  # noqa: PLC0415

    params = [p for p in generator.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    reader = None
    if reader_steps and reader_until:
        groups = component_groups(generator)
        reader_params = [*groups.get("encoder", []), *groups.get("condition", [])]
        reader = torch.optim.AdamW(reader_params, lr=lr, weight_decay=weight_decay)
    progress, history = 0, []
    if checkpoint is not None and Path(checkpoint).exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        generator.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if reader is not None and saved.get("reader") is not None:
            reader.load_state_dict(saved["reader"])
        progress, history = saved["progress"], saved["history"]
    rng = random.Random(seed)
    plan = []
    while len(plan) < updates * batch_size:
        block = list(keys)
        rng.shuffle(block)
        plan.extend((k, sample_cut(rows[k], rng, granularity=granularity,
                                   p_zero=p_zero)) for k in block)
    started = time.perf_counter()
    options = {"prefix": prefix, "window": window, "batch_size": batch_size,
               "vicreg": vicreg, "advantage": advantage}
    for update in range(progress, updates):
        scale = min(1.0, (update + 1) / max(warmup, 1))
        for opt in (optimizer, reader):
            if opt is not None:
                for group in opt.param_groups:
                    group["lr"] = lr * scale
        chosen = plan[update * batch_size:(update + 1) * batch_size]
        states.prefetch([k for k, _ in plan[(update + 1) * batch_size:
                                             (update + 3) * batch_size]])
        torch.manual_seed(seed * 100003 + update)
        drafter.train(True)
        generator.train()
        payloads = [states.get(k) for k, _ in chosen]
        if reader is not None and update < reader_until:
            for _ in range(reader_steps):
                optimizer.zero_grad(set_to_none=True)
                reader.zero_grad(set_to_none=True)
                _refresh_pass(drafter, generator, rows, chosen, payloads, **options)
                torch.nn.utils.clip_grad_norm_(params, clip)
                reader.step()
        optimizer.zero_grad(set_to_none=True)
        if reader is not None:
            reader.zero_grad(set_to_none=True)
        value = _refresh_pass(drafter, generator, rows, chosen, payloads, **options)
        torch.nn.utils.clip_grad_norm_(params, clip)
        optimizer.step()
        history.append(value)
        progress = update + 1
        if progress == 1 or progress % 25 == 0:
            log(f"refresh(prefix={prefix}) update {progress}/{updates} "
                f"loss={value:.4f} elapsed={time.perf_counter() - started:.0f}s")
        if checkpoint is not None and (progress % checkpoint_every == 0
                                       or progress == updates):
            pending = Path(str(checkpoint) + ".pending")
            torch.save({"model": generator.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "reader": reader.state_dict() if reader is not None else None,
                        "progress": progress, "history": history}, pending)
            pending.replace(checkpoint)
    drafter.train(False)
    generator.eval()
    return history


def effective_rank(matrix):
    """exp(entropy) of the normalised singular values of the centred matrix."""
    x = matrix.float() - matrix.float().mean(dim=0)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def centroid_probe(vectors, labels):
    """Leave-one-out nearest-centroid accuracy of predicting labels from vectors."""
    x = vectors.float()
    names = sorted(set(labels))
    index = torch.tensor([names.index(label) for label in labels])
    sums = torch.stack([x[index == i].sum(0) for i in range(len(names))])
    counts = torch.stack([(index == i).sum() for i in range(len(names))]).float()
    correct = 0
    for j in range(len(x)):
        s, c = sums.clone(), counts.clone()
        s[index[j]] -= x[j]
        c[index[j]] -= 1
        centroids = s / c.clamp_min(1).unsqueeze(1)
        correct += int(torch.cdist(x[j:j + 1], centroids).argmin() == index[j])
    return correct / len(x)


@torch.no_grad()
def generator_probe(drafter, payloads, rows, generator, *, name, prefix, window):
    """Prompt-use probes at t = 0 on the given rows (the DFlash pass criterion).

    Returns (records, stats): records score each row's own adapter and its
    domain's mean adapter (dW averaged over the probe rows of that domain) on
    [0, window); stats hold the condition's effective rank and how well a
    nearest-centroid probe recovers the domain from the condition.
    """
    drafter.train(False)
    generator.eval()
    keys = sorted(payloads)
    conditions, factors = [], {}
    for key in keys:
        with CaptureCondition(generator) as capture:
            f = generator_factors(generator, [cut_summary(payloads[key], rows[key], 0,
                                                          prefix=prefix)])
        conditions.append(capture.value[0])
        factors[key] = {n: tuple(v[0] for v in pair) for n, pair in f.items()}
    domains = [rows[k]["domain"] for k in keys]
    means = {d: domain_mean_factors([factors[k] for k, dk in zip(keys, domains,
                                                                  strict=True) if dk == d])
             for d in set(domains)}
    records = []
    for key, domain in zip(keys, domains, strict=True):
        row = rows[key]
        p = row["prompt_length"]
        hi = min(p + window, len(row["input_ids"]))
        for adapter, f in ((name, factors[key]), (f"{name}_dommean", means[domain])):
            c = score(drafter, payloads[key], row, f, hi, p, hi)
            if c is not None:
                records.append({"key": key, "domain": domain, "t": 0,
                                "adapter": adapter, "window": "probe", **c})
    stacked = torch.stack(conditions)
    stats = {"rows": len(keys), "condition_effective_rank": effective_rank(stacked),
             "condition_dim": int(stacked.shape[1]),
             "domain_probe_accuracy": centroid_probe(stacked.cpu(), domains),
             "chance": max(domains.count(d) for d in set(domains)) / len(domains)}
    return records, stats


@torch.no_grad()
def refresh_records(drafter, payload, row, generator, *, name, prefix, cuts, window):
    """O1-style records for a generator: its adapter at cut t, scored on
    [t, t + window) and on the following window."""
    p, length = row["prompt_length"], response_length(row)
    drafter.train(False)
    generator.eval()
    records = []
    for t in cuts:
        factors = generator_factors(generator, [cut_summary(payload, row, t,
                                                            prefix=prefix)])
        factors = {n: tuple(v[0] for v in pair) for n, pair in factors.items()}
        lo, hi = p + t, p + t + window
        nxt_hi = min(p + t + 2 * window, p + length)
        for which, (end, a, b) in (("score", (hi, lo, hi)),
                                   ("next", (nxt_hi, hi, nxt_hi))):
            c = score(drafter, payload, row, factors, end, a, b)
            if c is not None:
                records.append({"key": row["key"], "domain": row["domain"], "t": t,
                                "adapter": name, "window": which, **c})
    return records
