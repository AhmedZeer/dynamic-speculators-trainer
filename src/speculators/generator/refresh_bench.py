"""EAGLE3 refresh benchmark (plan "EAGLE3 Refresh Benchmark", 7 Dec 2026).

One fixed benchmark on long thinking answers. Every adapter is scored
teacher-forced on the 512 answer tokens after each cut c; refreshing
generators re-emit their LoRA at c and at c + 256 inside a scored window.

Pieces here (runner: ``scripts/refresh_bench/run.py``):

* token store + training cut rows (one refresh point per training row);
* feature tables keyed by (row key, answer offset): UltraBERT window means
  (layers 12/18/24, 2,304 dims) or last-token target states (12,288 dims);
* the big generator: the full A/B-head ``LoRAGenerator`` whose rank-32
  output is added to a frozen R01 static path (rank-concatenated, so the
  generator starts exactly at R01 when its B heads are zero);
* one training loop shared by the static arm (F3) and every generator;
* refresh scoring with input substitution (null / shuffled / neighbour);
* Test-Time Speculation adapted to EAGLE3: one Adam update per teacher-forced
  verification round on that round's verified tokens;
* representation measures for section 3a.
"""

import hashlib
import json
import math
import random
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from speculators.generator import headroom as hr
from speculators.models.eagle3.data import shift_batch
from speculators.train.data import CollateFn

CUTS = (0, 1024, 2048, 4096, 8192, 12288, 16384)
WINDOW = 512
REFRESH = 256
TRAIN_SPAN = 256
TRAIN_CAP = 16384
UB_MODEL = "dmis-lab/UltraBERT-150M"
UB_LAYERS = (12, 18, 24)
UB_WINDOWS = (512, 1024, 2048)


# --------------------------------------------------------------------- tokens


class TokenStore:
    """Rows as one flat int32/uint8 array (24K long rows do not fit as lists)."""

    def __init__(self):
        self.ids, self.mask, self.meta = [], [], {}
        self._offset = 0
        self.flat_ids = self.flat_mask = None

    def add(self, key, domain, prompt_length, input_ids, loss_mask, **extra):
        ids = np.asarray(input_ids, dtype=np.int32)
        self.ids.append(ids)
        self.mask.append(np.asarray(loss_mask, dtype=np.uint8))
        self.meta[key] = {"key": key, "domain": domain,
                          "prompt_length": int(prompt_length), "start": self._offset,
                          "length": len(ids), **extra}
        self._offset += len(ids)

    def freeze(self):
        self.flat_ids = np.concatenate(self.ids) if self.ids else np.zeros(0, np.int32)
        self.flat_mask = np.concatenate(self.mask) if self.mask else np.zeros(0, np.uint8)
        self.ids, self.mask = [], []
        return self

    def tokens(self, key, end=None):
        m = self.meta[key]
        end = m["length"] if end is None else min(end, m["length"])
        return self.flat_ids[m["start"]:m["start"] + end]

    def row(self, key, end=None):
        m = self.meta[key]
        end = m["length"] if end is None else min(end, m["length"])
        lo = m["start"]
        return {**m, "input_ids": self.flat_ids[lo:lo + end].tolist(),
                "loss_mask": self.flat_mask[lo:lo + end].tolist()}

    def save(self, path):
        path = Path(path)
        np.savez(path, ids=self.flat_ids, mask=self.flat_mask)
        path.with_suffix(".json").write_text(json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        path = Path(path)
        store = cls()
        data = np.load(path if path.suffix == ".npz" else path.with_suffix(".npz"))
        store.flat_ids, store.flat_mask = data["ids"], data["mask"]
        store.meta = json.loads(path.with_suffix(".json").read_text())
        store._offset = len(store.flat_ids)  # noqa: SLF001
        return store


class RowView(Mapping):
    """Mapping key -> row dict truncated at ``ends[key]`` (built on access)."""

    def __init__(self, store, ends):
        self.store, self.ends = store, dict(ends)

    def __getitem__(self, key):
        return self.store.row(key, self.ends[key])

    def __iter__(self):
        return iter(self.ends)

    def __len__(self):
        return len(self.ends)


def answer_length(meta):
    return meta["length"] - meta["prompt_length"]


def training_cut(prompt_length, length, rng, *, span=TRAIN_SPAN, cap=TRAIN_CAP,
                 step=REFRESH):
    """Refresh point c for one training row, or None if no c fits.

    c is uniform over the multiples of ``step`` below the answer length; a draw
    whose row (prompt + c + span) is longer than ``cap`` is redrawn, which is
    the same as drawing uniformly from the feasible multiples.
    """
    answer = length - prompt_length
    feasible = [c for c in range(0, answer, step) if prompt_length + c + span <= cap]
    if not feasible:
        return None
    return rng.choice(feasible)


def build_cut_rows(store, keys, seed):
    """{key: c} plus {key: end} with end = prompt + c + 256 (clipped to the row)."""
    cuts, ends = {}, {}
    for key in keys:
        m = store.meta[key]
        rng = random.Random(f"cut/{seed}/{key}")
        c = training_cut(m["prompt_length"], m["length"], rng)
        if c is None:
            continue
        cuts[key] = c
        ends[key] = min(m["prompt_length"] + c + TRAIN_SPAN, m["length"])
    return cuts, ends


def eval_cuts(meta, cuts=CUTS, window=WINDOW, max_len=None):
    """Cuts c whose scored window [c, c + window) lies inside the answer (and,
    optionally, inside ``max_len`` total tokens)."""
    answer = answer_length(meta)
    out = [c for c in cuts if c + window <= answer]
    if max_len is not None:
        out = [c for c in out if meta["prompt_length"] + c + window <= max_len]
    return out


def refresh_points(cuts):
    """Answer offsets at which a refreshing generator reads its input."""
    return sorted({p for c in cuts for p in (c, c + REFRESH)})


# ------------------------------------------------------------------- features


class FeatureTable:
    """float16 vectors keyed by (row key, answer offset) with a content hash."""

    def __init__(self, index, values, meta=None):
        self.index, self.values, self.meta = index, values, meta or {}

    @classmethod
    def build(cls, items, meta=None):
        keys = [k for k, _ in items]
        values = torch.stack([v.to(torch.float16).cpu() for _, v in items]) \
            if items else torch.zeros(0, 0, dtype=torch.float16)
        return cls({k: i for i, k in enumerate(keys)}, values, meta)

    def __contains__(self, item):
        return self._name(*item) in self.index

    @staticmethod
    def _name(key, offset):
        return f"{key}@{int(offset)}"

    def get(self, key, offset):
        name = self._name(key, offset)
        if name not in self.index:
            raise KeyError(f"No feature for {name}")
        return self.values[self.index[name]]

    def digest(self):
        h = hashlib.sha256()
        h.update(json.dumps(sorted(self.index.items())).encode())
        h.update(self.values.contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def save(self, path):
        path = Path(path)
        pending = path.with_suffix(".pending")
        torch.save({"index": self.index, "values": self.values,
                    "meta": {**self.meta, "sha256": self.digest()}}, pending)
        pending.replace(path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        table = cls(saved["index"], saved["values"], saved["meta"])
        if saved["meta"].get("sha256") and saved["meta"]["sha256"] != table.digest():
            raise ValueError(f"Feature table {path} does not match its hash")
        return table

    def merged(self, other):
        index = dict(self.index)
        rows = [self.values]
        extra = [k for k in other.index if k not in index]
        for k in extra:
            index[k] = len(index)
        if extra:
            rows.append(other.values[[other.index[k] for k in extra]])
        values = torch.cat(rows) if self.values.numel() else other.values[
            [other.index[k] for k in extra]]
        return FeatureTable(index, values, {**self.meta, **other.meta})


def window_ids(tokens, prompt_length, offset, width):
    """Token ids of the ``width`` tokens before answer offset ``offset``
    (crossing into the prompt when offset < width)."""
    end = prompt_length + offset
    return tokens[max(0, end - width):end]


class UltraBERT:
    """Mean of non-special-token states of layers 12/18/24 over window text."""

    def __init__(self, device="cuda", model=UB_MODEL, revision=None, max_length=None,
                 dtype=torch.bfloat16):
        from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision,
                                                       trust_remote_code=True)
        self.tokenizer.truncation_side = "left"  # keep the text nearest the refresh
        self.model = AutoModel.from_pretrained(model, revision=revision,
                                               trust_remote_code=True,
                                               torch_dtype=dtype).to(device).eval()
        limit = getattr(self.model.config, "max_position_embeddings", None) or 8192
        self.max_length = min(max_length or limit, limit)
        self.device = torch.device(device)

    @torch.no_grad()
    def encode(self, texts, batch_tokens=65536):
        """[n, 2304] float32, batched by length."""
        enc = [self.tokenizer(t, truncation=True, max_length=self.max_length,
                              return_special_tokens_mask=True) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(enc[i]["input_ids"]))
        out = [None] * len(texts)
        i = 0
        while i < len(order):
            longest = len(enc[order[i]]["input_ids"])
            j = i
            while j < len(order):
                longest = max(longest, len(enc[order[j]]["input_ids"]))
                if (j - i + 1) * longest > batch_tokens and j > i:
                    break
                j += 1
            group = order[i:j]
            width = max(len(enc[g]["input_ids"]) for g in group)
            pad = self.tokenizer.pad_token_id or 0
            ids = torch.full((len(group), width), pad, dtype=torch.long)
            attn = torch.zeros((len(group), width), dtype=torch.long)
            keep = torch.zeros((len(group), width), dtype=torch.bool)
            for r, g in enumerate(group):
                n = len(enc[g]["input_ids"])
                ids[r, :n] = torch.tensor(enc[g]["input_ids"])
                attn[r, :n] = 1
                keep[r, :n] = ~torch.tensor(enc[g]["special_tokens_mask"], dtype=torch.bool)
            result = self.model(input_ids=ids.to(self.device),
                                attention_mask=attn.to(self.device),
                                output_hidden_states=True)
            keep = keep.to(self.device)
            denom = keep.sum(1, keepdim=True).clamp_min(1)
            parts = [(result.hidden_states[layer].float() * keep.unsqueeze(-1)).sum(1)
                     / denom for layer in UB_LAYERS]
            vectors = torch.cat(parts, dim=-1).cpu()
            for r, g in enumerate(group):
                out[g] = vectors[r]
            i = j
        return torch.stack(out) if out else torch.zeros(0, 768 * len(UB_LAYERS))


def ultrabert_features(encoder, decode, store, points, width, *, log=print,
                       chunk=2048):
    """FeatureTable for [(key, offset)] windows of ``width`` tokens."""
    items = []
    started = time.perf_counter()
    for position in range(0, len(points), chunk):
        block = points[position:position + chunk]
        texts = []
        for key, offset in block:
            m = store.meta[key]
            ids = window_ids(store.tokens(key), m["prompt_length"], offset, width)
            texts.append(decode(ids.tolist()))
        vectors = encoder.encode(texts)
        items.extend((FeatureTable._name(k, o), v)  # noqa: SLF001
                     for (k, o), v in zip(block, vectors, strict=True))
        log(f"ultrabert W={width}: {position + len(block)}/{len(points)} "
            f"({time.perf_counter() - started:.0f}s)")
    table = FeatureTable.build([(k, v) for k, v in items],
                               {"kind": "ultrabert", "width": width, "model": UB_MODEL,
                                "layers": list(UB_LAYERS)})
    table.index = {k: i for i, (k, _) in enumerate(items)}
    return table


def last_token_vector(payload, prompt_length, offset):
    """Target aux-layer states (3 x 4096) of the last token before the refresh."""
    return payload["hidden_states"][prompt_length + offset - 1, :-1].flatten().float()


# ------------------------------------------------------------------ generator


class BigGenerator(torch.nn.Module):
    """Full A/B-head generator on top of a frozen static path.

    factors(x) = concat_rank(static, generated(x)); AdapterLinear's alpha/r
    scale is fixed, so the static part is applied exactly as alone. Generated
    B heads start at zero, so the untrained generator is the static adapter.
    """

    def __init__(self, input_dim, shapes, static, *, rank=32, architecture=None):
        from speculators.generator.model import LoRAGenerator  # noqa: PLC0415

        super().__init__()
        self.inner = LoRAGenerator(input_dim, shapes, rank, architecture, 8)
        self.names = list(shapes)
        for name, (a, b) in static.items():
            self.register_buffer(f"static_a_{name}", a.detach().float().clone())
            self.register_buffer(f"static_b_{name}", b.detach().float().clone())
        self.override = None  # fixed condition vector (null control)

    @property
    def condition(self):
        return self.inner.condition

    def conditions(self, vectors, lengths):
        """Condition vectors [n, c] for singleton contexts."""
        inner = self.inner
        dtype = inner.encoder[0].weight.dtype
        x = torch.cat([vectors.to(dtype),
                       lengths.float().log1p().to(dtype).unsqueeze(-1)], dim=-1)
        encoded = inner.encoder(x)
        pooled = torch.cat([encoded, torch.zeros_like(encoded),
                            encoded.new_full((len(encoded), 1), math.log1p(1))], dim=-1)
        return inner.condition(pooled)

    def factors_from_condition(self, condition):
        generated = self.inner.decode_factors(condition, None)
        n = condition.shape[0]
        out = {}
        for name, (a, b) in generated.items():
            sa = getattr(self, f"static_a_{name}").expand(n, -1, -1)
            sb = getattr(self, f"static_b_{name}").expand(n, -1, -1)
            out[name] = (torch.cat([sa, a.float()], dim=-2),
                         torch.cat([sb, b.float()], dim=-1))
        return out

    def forward(self, vectors, lengths):
        condition = self.conditions(vectors, lengths)
        if self.override is not None:
            condition = self.override.to(condition).expand_as(condition)
        return self.factors_from_condition(condition)


def single(factors, i):
    return {n: tuple(v[i] for v in pair) for n, pair in factors.items()}


# ------------------------------------------------------------------- training


def plateaued(history, window=200, span=50, tolerance=0.01, minimum=400):
    """Training loss improved < ``tolerance`` (relative) over ``window`` updates."""
    if len(history) < max(minimum, window + span):
        return False
    new = sum(history[-span:]) / span
    old = sum(history[-window - span:-window]) / span
    return (old - new) / max(abs(old), 1e-12) < tolerance


class StaggeredDynamics:
    """Loss-change allocation, update ratio and gradient share per component
    (same definitions as ``dynamics.DynamicsLogger``), with the snapshots kept
    on the CPU so a 0.6B-parameter generator fits next to vLLM on 40 GB. Due at
    ``update + offset`` so generators trained together do not overlap."""

    def __init__(self, generator, interval, offset):
        from speculators.generator.compact import component_groups  # noqa: PLC0415

        self.groups = component_groups(generator)
        self.interval, self.offset = interval, offset
        self.pending = None  # (update, {group: [delta]}, {group: [grad]}) on CPU
        self.before = self.grads = None

    def due(self, update):
        return (update + 1 + self.offset) % self.interval == 0

    @staticmethod
    def _grad(p):
        return p.grad if p.grad is not None else torch.zeros_like(p)

    @torch.no_grad()
    def pre_clip(self, update):
        metrics = {}
        if self.pending is not None:
            step, deltas, grads = self.pending
            lca = {}
            for name, ps in self.groups.items():
                lca[name] = sum(
                    float((0.5 * (g0.to(p.device) + self._grad(p).float()) * d.to(p.device))
                          .sum())
                    for p, g0, d in zip(ps, grads[name], deltas[name], strict=True))
            total = sum(abs(v) for v in lca.values()) or 1.0
            for name, value in lca.items():
                metrics[f"dynamics/lca/{name}"] = value
                metrics[f"dynamics/lca_share/{name}"] = abs(value) / total
            metrics["dynamics/lca/total"] = sum(lca.values())
            metrics["dynamics/lca_update"] = step + 1
            self.pending = None
        if self.due(update):
            norms = {name: math.sqrt(sum(float(self._grad(p).float().pow(2).sum())
                                         for p in ps))
                     for name, ps in self.groups.items()}
            total = math.sqrt(sum(v * v for v in norms.values())) or 1.0
            for name, value in norms.items():
                metrics[f"dynamics/grad_norm/{name}"] = value
                metrics[f"dynamics/grad_share/{name}"] = (value / total) ** 2
            self.before = {n: [p.detach().float().cpu() for p in ps]
                           for n, ps in self.groups.items()}
            self.grads = {n: [self._grad(p).detach().float().cpu() for p in ps]
                          for n, ps in self.groups.items()}
        return metrics

    @torch.no_grad()
    def post_step(self, update):
        if self.before is None:
            return {}
        metrics, deltas = {}, {}
        for name, ps in self.groups.items():
            deltas[name] = [(p.detach().float() - b.to(p.device)).cpu()
                            for p, b in zip(ps, self.before[name], strict=True)]
            step = math.sqrt(sum(float(d.pow(2).sum()) for d in deltas[name]))
            weight = math.sqrt(sum(float(b.pow(2).sum()) for b in self.before[name]))
            metrics[f"dynamics/update_ratio/{name}"] = step / max(weight, 1e-12)
            metrics[f"dynamics/update_norm/{name}"] = step
        self.pending = (update, deltas, self.grads)
        self.before = self.grads = None
        return metrics


class Arm:
    """One model trained in a shared pass: a static LoRA (``start``), a
    generator reading ``inputs(key) -> (vector, length)``, or free codes
    (``codes`` + ``index``) through a generator's writer."""

    def __init__(self, name, *, start=None, generator=None, inputs=None, codes=None,
                 index=None, lr=1e-4, weight_decay=0.01, dynamics=None,
                 checkpoint=None, stop=None, every=None, offload=True):
        self.name, self.generator, self.inputs = name, generator, inputs
        self.codes, self.index, self.dynamics = codes, index, dynamics
        self.checkpoint, self.stop, self.every = checkpoint, stop, every
        self.lr = lr
        self.params = None
        if generator is None:
            self.params = {n: (a.detach().clone().float().requires_grad_(True),
                               b.detach().clone().float().requires_grad_(True))
                           for n, (a, b) in start.items()}
            self.flat = [t for pair in self.params.values() for t in pair]
        else:
            self.flat = [p for p in generator.parameters() if p.requires_grad]
            if codes is not None:
                seen = {id(p) for p in self.flat}
                self.flat += [p for p in codes.parameters() if id(p) not in seen]
        # Generators keep AdamW on the CPU (fp32 master copy + moments): a
        # 0.6B-parameter generator's optimizer does not fit next to vLLM in 40 GB.
        self.offload = generator is not None and offload
        if self.offload:
            pin = torch.cuda.is_available()
            self.master = [(lambda t: t.pin_memory() if pin else t)(
                               p.detach().float().cpu()).requires_grad_(True)
                           for p in self.flat]
            self.optimizer = torch.optim.AdamW(self.master, lr=lr,
                                               weight_decay=weight_decay)
        else:
            self.optimizer = torch.optim.AdamW(self.flat, lr=lr,
                                               weight_decay=weight_decay)
        self.progress, self.history, self.extra, self.done = 0, [], [], False
        if checkpoint is not None and Path(checkpoint).exists():
            self.load(checkpoint)

    def state(self):
        out = {"optimizer": self.optimizer.state_dict(), "progress": self.progress,
               "history": self.history, "extra": self.extra, "done": self.done}
        if self.generator is None:
            out["factors"] = {n: tuple(t.detach().cpu() for t in p)
                              for n, p in self.params.items()}
        else:
            out["model"] = self.generator.state_dict()
            if self.codes is not None:
                out["codes"] = self.codes.state_dict()
        return out

    def save(self):
        if self.checkpoint is None:
            return
        pending = Path(str(self.checkpoint) + ".pending")
        torch.save(self.state(), pending)
        pending.replace(self.checkpoint)

    def load(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if self.generator is None:
            for n, (a, b) in saved["factors"].items():
                self.params[n][0].data.copy_(a)
                self.params[n][1].data.copy_(b)
        else:
            self.generator.load_state_dict(saved["model"])
            if self.codes is not None:
                self.codes.load_state_dict(saved["codes"])
        if self.offload:
            with torch.no_grad():
                for q, p in zip(self.master, self.flat, strict=True):
                    q.copy_(p.detach().float().cpu())
        self.optimizer.load_state_dict(saved["optimizer"])
        self.progress, self.history = saved["progress"], saved["history"]
        self.extra, self.done = saved["extra"], saved.get("done", False)

    def step(self, clip):
        torch.nn.utils.clip_grad_norm_(self.flat, clip)
        if not self.offload:
            self.optimizer.step()
            return
        for q, p in zip(self.master, self.flat, strict=True):
            q.grad = (p.grad.detach().float().cpu() if p.grad is not None
                      else torch.zeros_like(q))
            p.grad = None
        self.optimizer.step()
        with torch.no_grad():
            for q, p in zip(self.master, self.flat, strict=True):
                p.copy_(q.to(p.device, non_blocking=True))
                q.grad = None

    def factors(self):
        return {n: tuple(t.detach() for t in p) for n, p in self.params.items()}

    def batch_factors(self, keys, device):
        if self.codes is not None:
            index = torch.tensor([self.index[k] for k in keys], device=device)
            return self.generator.factors_from_condition(self.codes(index))
        vectors, lengths = zip(*(self.inputs(k) for k in keys), strict=True)
        return self.generator(torch.stack(vectors).to(device),
                              torch.tensor(lengths, device=device))


def train_cuts(drafter, states, rows, cuts, order, arms, *, batch_size=16,
               warmup=100, clip=0.85, log=print, checkpoint_every=100,
               max_updates=None, noise=True, context=None):
    """Train ``arms`` together on batches of ``order`` (row keys, repeated
    cyclically when ``max_updates`` exceeds one pass): each row's states are
    extracted once and used by every arm. Loss on [p + c, p + c + 256).
    Arms resume from their checkpoints and stop on their own ``stop``."""
    total = max_updates if max_updates is not None else len(order) // batch_size
    started = time.perf_counter()
    device = drafter.device
    for update in range(min(a.progress for a in arms), total):
        active = [a for a in arms if a.progress == update and not a.done]
        if not active:
            continue
        lo = (update * batch_size) % len(order)
        chosen = [order[(lo + i) % len(order)] for i in range(batch_size)]
        states.prefetch([order[(lo + batch_size + i) % len(order)]
                         for i in range(2 * batch_size)])
        payloads = [states.get(k) for k in chosen]
        batches = None
        for arm in active:
            for group in arm.optimizer.param_groups:
                group["lr"] = arm.lr * min(1.0, (update + 1) / max(warmup, 1))
            torch.manual_seed(update * 100003 + 17)
            drafter.train(True)
            arm.optimizer.zero_grad(set_to_none=True)
            if batches is None:
                batches = []
                for payload, key in zip(payloads, chosen, strict=True):
                    row = rows[key]
                    end = len(row["input_ids"])
                    batches.append((payload, row, end, row["prompt_length"] + cuts[key],
                                    end))
            value = 0.0
            if arm.generator is None:
                for item in batches:
                    loss, _ = drafter.forward(
                        capped_batch(drafter, item, context, noise), arm.params)
                    (loss / batch_size).backward()
                    value += float(loss.detach()) / batch_size
            else:
                arm.generator.train()
                factors = arm.batch_factors(chosen, device)
                leaves = {n: tuple(v.detach().requires_grad_(True) for v in pair)
                          for n, pair in factors.items()}
                for i, item in enumerate(batches):
                    loss, _ = drafter.forward(
                        capped_batch(drafter, item, context, noise), single(leaves, i))
                    (loss / batch_size).backward()
                    value += float(loss.detach()) / batch_size
                kept = [(v, leaf.grad) for n, pair in factors.items()
                        for v, leaf in zip(pair, leaves[n], strict=True)
                        if leaf.grad is not None and v.requires_grad]
                torch.autograd.backward([v for v, _ in kept], [g for _, g in kept])
                del factors, leaves, kept
            metrics = arm.dynamics.pre_clip(update) if arm.dynamics is not None else {}
            arm.step(clip)
            if arm.dynamics is not None:
                metrics.update(arm.dynamics.post_step(update))
            arm.history.append(value)
            arm.progress = update + 1
            if metrics:
                arm.extra.append({"update": arm.progress, **metrics})
            if arm.every is not None:
                out = arm.every(arm.progress, arm)
                if out:
                    arm.extra.append({"update": arm.progress, **out})
            if arm.stop is not None and arm.stop(arm.history):
                arm.done = True
                log(f"{arm.name}: plateau at update {arm.progress}")
            if arm.progress % checkpoint_every == 0 or arm.progress == total or arm.done:
                arm.save()
        if update == 0 or (update + 1) % 25 == 0:
            losses = " ".join(f"{a.name}={a.history[-1]:.4f}" for a in active)
            log(f"update {update + 1}/{total} {losses} "
                f"elapsed={time.perf_counter() - started:.0f}s")
    drafter.train(False)
    for arm in arms:
        if arm.generator is not None:
            arm.generator.eval()
    return arms


@torch.no_grad()
def condition_probe(generator, vectors, lengths, domains):
    """Effective rank of the condition and its nearest-centroid domain accuracy."""
    generator.eval()
    cond = generator.conditions(vectors, lengths).float().cpu()
    return {"condition_effective_rank": hr.effective_rank(cond),
            "domain_accuracy": hr.centroid_probe(cond, domains)}


# -------------------------------------------------------------------- scoring


@torch.no_grad()
def score_static(drafter, payload, row, factors, cuts, name):
    p = row["prompt_length"]
    out = []
    for c in cuts:
        counts = hr.score(drafter, payload, row, factors, p + c + WINDOW, p + c,
                          p + c + WINDOW)
        if counts is not None:
            out.append({"key": row["key"], "domain": row["domain"], "t": c,
                        "adapter": name, "window": "score", **counts})
    return out


@torch.no_grad()
def score_refresh(drafter, payload, row, factors_at, cuts, name):
    """Adapter from ``factors_at(offset)`` on [c, c+256), a new one on
    [c+256, c+512) (the generator refreshes every 256 tokens)."""
    p = row["prompt_length"]
    out = []
    for c in cuts:
        total = {}
        for offset in (c, c + REFRESH):
            counts = hr.score(drafter, payload, row, factors_at(offset),
                              p + offset + REFRESH, p + offset, p + offset + REFRESH)
            if counts is not None:
                hr.add_counts(total, counts)
        if total:
            out.append({"key": row["key"], "domain": row["domain"], "t": c,
                        "adapter": name, "window": "score", **total})
    return out


# ------------------------------------------------------------------------ TTS


def fresh_lora(shapes, rank, device, seed):
    """Rank-r LoRA in the standard init (A Kaiming-uniform, B zero)."""
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name, (in_features, out_features) in shapes.items():
        bound = 1.0 / math.sqrt(in_features)  # kaiming_uniform(a=sqrt(5)) bound
        a = (torch.rand(rank, in_features, generator=gen) * 2 - 1) * bound
        out[name] = (a.to(device), torch.zeros(out_features, rank, device=device))
    return out


def window_batch(drafter, payload, row, begin, end, lo, hi, noise=False):
    """Like Drafter.batch for one row, with the input starting at ``begin``
    (true position ids kept) so a long walk's context can be capped."""
    ids = payload["token_ids"][begin:end]
    states = payload["hidden_states"][begin:end]
    full = torch.tensor(row["loss_mask"][begin:end], dtype=torch.bool)
    mask = torch.zeros_like(full)
    mask[lo - begin:hi - begin] = full[lo - begin:hi - begin]
    sample = shift_batch({
        "input_ids": ids, "hidden_states": states[:, :-1].flatten(1),
        "verifier_last_hidden_states": states[:, -1], "loss_mask": mask,
        "lengths": torch.tensor([len(ids)]),
        "position_ids": torch.arange(begin, end)})
    total = (len(sample["input_ids"]) + drafter.block - 1) // drafter.block * drafter.block
    width = sample["verifier_last_hidden_states"].shape[-1]
    batch = CollateFn(total, width, dtype=drafter.dtype)([sample])
    batch = {k: v.to(drafter.device) for k, v in batch.items()
             if isinstance(v, torch.Tensor)}
    if noise and drafter.noise_std:
        x = batch["hidden_states"]
        batch["hidden_states"] = x + 2 * (torch.rand_like(x) - 0.5) * drafter.noise_std
    return batch


def capped_batch(drafter, item, context, noise=False):
    """Drafter batch for (payload, row, end, lo, hi) whose input starts at most
    ``context`` tokens before ``lo`` (true position ids kept); None = full."""
    payload, row, end, lo, hi = item
    if context is None or lo - context <= 0:
        return drafter.batch([item], noise=noise)
    return window_batch(drafter, payload, row, lo - context, end, lo, hi, noise=noise)


def tts_walk(drafter, payload, row, *, rank, lr, until, context=2048, seed=0,
             clip=1.0, log_every=0, log=print):
    """Test-Time Speculation on one answer, teacher-forced.

    From answer token 0: at round start i, the current adapter's draft depth
    correctness at i gives the round length k = 1 + accepted drafts (bonus
    token included); one Adam step on the k verified tokens [i, i+k) follows.
    The update forward runs before the step, so its counts score every answer
    position with the adapter current when it was drafted. Returns
    ({round-start offset: counts}, rounds, seconds). The drafter input is
    capped to the last ``context`` tokens (true positions kept).
    """
    p = row["prompt_length"]
    stop = min(p + until, len(row["input_ids"]) - 1)
    factors = fresh_lora(drafter.shapes, rank, drafter.device, seed)
    params = {n: (a.clone().requires_grad_(True), b.clone().requires_grad_(True))
              for n, (a, b) in factors.items()}
    flat = [t for pair in params.values() for t in pair]
    optimizer = torch.optim.Adam(flat, lr=lr)
    drafter.train(False)
    result, rounds, i = {}, 0, p
    started = time.perf_counter()
    while i < stop:
        begin = max(0, i + 4 - context)
        with torch.no_grad():
            _, metrics = drafter.forward(
                window_batch(drafter, payload, row, begin, i + 1, i, i + 1), params)
        c = hr.counts(metrics)
        if c["full_acc_0_total"] == 0:  # position not in the loss mask
            i += 1
            continue
        k = 1 + int(round(sum(c[f"full_acc_{d}_sum"] for d in range(hr.DEPTHS))))
        hi = min(i + k, stop)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = drafter.forward(
            window_batch(drafter, payload, row, max(0, hi - context), hi, i, hi), params)
        result[i - p] = hr.counts(metrics)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flat, clip)
            optimizer.step()
        rounds += 1
        i = hi
        if log_every and rounds % log_every == 0:
            log(f"tts r={rank} lr={lr:g} {row['key']}: offset {i - p}, "
                f"{rounds} rounds, {time.perf_counter() - started:.0f}s")
    return result, rounds, time.perf_counter() - started


def fit_capped(drafter, payload, row, start, *, end, lo, hi, steps, lr):
    """``headroom.fit`` (full family) with the input starting at ``lo``."""
    adapter = hr.AdapterFit(start, "full", drafter.device, lr=lr)
    batch = window_batch(drafter, payload, row, lo if lo > 0 else 0, end, lo, hi) \
        if lo > row["prompt_length"] else drafter.batch([(payload, row, end, lo, hi)])
    for _ in range(steps):
        adapter.step(drafter, batch)
    return adapter.detached()


def tts_window(result, c):
    return hr.window_from_chunks(result, c, c + WINDOW)


# ------------------------------------------------------ representation (3a)


def standardize(x):
    x = x.double()
    return (x - x.mean(0)) / x.std(0).clamp_min(1e-8)


def retrieval_top1(queries, candidates, query_rows, candidate_rows):
    """Share of queries whose nearest candidate (cosine on standardized
    features) is the same answer."""
    if not len(queries):
        return math.nan
    both = standardize(torch.cat([queries, candidates]))
    q = torch.nn.functional.normalize(both[:len(queries)], dim=-1)
    c = torch.nn.functional.normalize(both[len(queries):], dim=-1)
    best = (q @ c.T).argmax(1).tolist()
    return sum(candidate_rows[j] == r for j, r in zip(best, query_rows, strict=True)) \
        / len(queries)


def eta_squared(x, labels):
    """Share of the standardized feature variance explained by the label."""
    x = standardize(x)
    total = float(x.pow(2).sum())
    between = 0.0
    for label in set(labels):
        idx = torch.tensor([i for i, v in enumerate(labels) if v == label])
        between += len(idx) * float(x[idx].mean(0).pow(2).sum())
    return between / max(total, 1e-12)


def kfold_centroid(x, labels, folds=5, seed=0):
    x = torch.nn.functional.normalize(standardize(x), dim=-1)
    order = list(range(len(x)))
    random.Random(seed).shuffle(order)
    names = sorted(set(labels))
    correct = 0
    for f in range(folds):
        test = set(order[f::folds])
        train = [i for i in order if i not in test]
        cents = torch.stack([x[[i for i in train if labels[i] == n]].mean(0)
                             for n in names])
        for i in test:
            correct += names[int((x[i] @ cents.T).argmax())] == labels[i]
    return correct / len(x)


def participation_ratio(x):
    x = x.double() - x.double().mean(0)
    s = torch.linalg.svdvals(x) ** 2
    return float(s.sum() ** 2 / s.pow(2).sum().clamp_min(1e-30))


def linear_cka_gram(k, l):
    """Linear CKA between two (uncentered) Gram matrices."""
    n = k.shape[0]
    h = torch.eye(n, dtype=torch.float64) - 1.0 / n
    kc, lc = h @ k.double() @ h, h @ l.double() @ h
    return float((kc * lc).sum() / (kc.norm() * lc.norm()).clamp_min(1e-30))


def linear_cka(x, y):
    x, y = standardize(x), standardize(y)
    return linear_cka_gram(x @ x.T, y @ y.T)


def delta_gram(factor_list, scale):
    """<dW_i, dW_j> summed over modules, dW = scale * B A."""
    from speculators.generator.dynamics import factor_gram  # noqa: PLC0415

    names = list(factor_list[0])
    return sum(factor_gram([f[n] for f in factor_list], scale=scale) for n in names)
