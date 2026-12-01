import types

import pytest
import torch

from speculators.generator import headroom as hr
from speculators.generator.compact import CompactLoRAGenerator
from speculators.generator.config import Architecture

SHAPES = {"q_proj": (6, 5), "v_proj": (6, 3)}
RANK = 2


def start_factors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: (torch.randn(RANK, i, generator=g), torch.randn(o, RANK, generator=g))
            for n, (i, o) in SHAPES.items()}


class StubDrafter:
    """Loss = masked mean of a token-dependent quadratic in dW = B A."""

    device = torch.device("cpu")
    shapes = SHAPES

    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.targets = {n: torch.randn(o, i, generator=g) for n, (i, o) in SHAPES.items()}

    def train(self, mode=True):
        self.training = mode

    def batch(self, items, *, noise=False):  # noqa: ARG002
        payload, row, end, lo, hi = items[0]
        mask = torch.zeros(end, dtype=torch.bool)
        mask[lo:hi] = torch.tensor(row["loss_mask"][lo:hi], dtype=torch.bool)
        return {"loss_mask": mask, "weights": payload["w"][:end]}

    def forward(self, batch, factors):
        w = batch["weights"][batch["loss_mask"]]
        err = sum(((b @ a) - self.targets[n]).pow(2).mean()
                  for n, (a, b) in factors.items())
        loss = err * (1 + w.mean() if len(w) else 1.0)
        n = float(batch["loss_mask"].sum())
        acc = torch.exp(-err.detach())
        metrics = {}
        for kind in ("full_acc", "cond_acc"):
            for d in range(hr.DEPTHS):
                metrics[f"{kind}_{d}_sum"] = acc**(d + 1) * n
                metrics[f"{kind}_{d}_total"] = torch.tensor(n)
        return loss, metrics


def row(length=40, prompt=5, key="math-00001/train/0", domain="math"):
    return {"key": key, "domain": domain, "input_ids": list(range(length)),
            "loss_mask": [0] * prompt + [1] * (length - prompt),
            "prompt_length": prompt, "finish_reason": "stop"}


def payload(length=40):
    return {"w": torch.linspace(0, 1, length)}


def test_tau_sums_cumulative_acceptance():
    c = {}
    for d, a in enumerate((0.8, 0.6, 0.4)):
        for kind in ("full_acc", "cond_acc"):
            c[f"{kind}_{d}_sum"], c[f"{kind}_{d}_total"] = a * 10, 10.0
    assert hr.tau(c) == pytest.approx(2.8)
    assert hr.tau_readout(c) == pytest.approx(1 + 0.8 + 0.48 + 0.192)


def test_core_family_starts_at_static_and_full_is_a_copy():
    start = start_factors()
    for family in ("core", "full"):
        adapter = hr.AdapterFit(start, family, torch.device("cpu"), lr=1e-2)
        for name, (a, b) in adapter.factors().items():
            torch.testing.assert_close(a, start[name][0])
            torch.testing.assert_close(b, start[name][1])
    full = hr.AdapterFit(start, "full", torch.device("cpu"), lr=1e-2)
    with torch.no_grad():
        full.params["q_proj"][0].add_(1)
    assert not torch.equal(start["q_proj"][0], full.params["q_proj"][0])


@pytest.mark.parametrize("family", ["core", "full"])
def test_fit_lowers_window_loss(family):
    drafter, r, p = StubDrafter(), row(), payload()
    start = start_factors()
    batch = drafter.batch([(p, r, 30, 10, 30)])
    before = float(drafter.forward(batch, start)[0])
    fitted = hr.fit(drafter, p, r, start, family, end=30, lo=10, hi=30, steps=20,
                    lr=3e-2)
    assert float(drafter.forward(batch, fitted)[0]) < before


def test_sequential_scores_every_chunk_before_stepping():
    drafter, r, p = StubDrafter(), row(length=45), payload(45)
    start = start_factors()
    chunks = hr.sequential(drafter, p, r, start, "core", chunk=16, lr=1e-2)
    assert sorted(chunks) == [0, 16, 32]
    first = hr.score(drafter, p, r, start, 5 + 16, 5, 5 + 16)
    assert chunks[0] == first  # first chunk is scored by the unadapted start
    window = hr.window_from_chunks(chunks, 16, 40)
    assert window["full_acc_0_total"] == chunks[16]["full_acc_0_total"] + chunks[32][
        "full_acc_0_total"]


def test_o1_row_records_cover_adapters_and_cuts():
    drafter, r, p = StubDrafter(), row(length=5 + 40), payload(45)
    static = start_factors()
    records = hr.o1_row(drafter, p, r, static=static, domain_adapter=start_factors(3),
                        cuts=[0, 16], window=16,
                        steps={"prefix": 2, "hindsight": 3},
                        lrs={f"{m}_{f}": 1e-2 for m in ("tts", "prefix", "hindsight")
                             for f in ("full", "core")}, chunk=8)
    seen = {(x["t"], x["adapter"], x["window"]) for x in records}
    assert (0, "prefix_core", "score") not in seen  # no prefix at t = 0
    for t in (0, 16):
        for name in ("base", "static", "domain", "tts_full", "tts_core",
                     "hindsight_full", "hindsight_core"):
            assert (t, name, "score") in seen
    assert (16, "prefix_full", "score") in seen
    assert (0, "hindsight_core", "next") in seen
    # The follow-on window at t=16 is partial (16 + 2*16 > 40): still scored, for
    # every adapter alike; its token count travels in the record totals.
    assert (16, "hindsight_core", "next") in seen
    assert (16, "static", "next") in seen


def test_select_rows_is_deterministic_and_skips_truncated():
    rows = [row(length=100 + i, key=f"math-00001/train/{i}") for i in range(20)]
    rows[0]["finish_reason"] = "length"
    a = hr.select_rows(rows, [("math", 5, 100)], seed=0)
    b = hr.select_rows(list(reversed(rows)), [("math", 5, 100)], seed=0)
    assert [x["key"] for x in a] == [x["key"] for x in b]
    assert rows[0]["key"] not in {x["key"] for x in a}
    with pytest.raises(ValueError, match="need"):
        hr.select_rows(rows, [("math", 30, 100)], seed=0)
    assert hr.cuts_for(1600, (0, 512, 1024, 2048), 512) == [0, 512, 1024]


def test_pack_respects_budget():
    rows = {k: {"input_ids": list(range(n))} for k, n in
            (("a", 5), ("b", 4), ("c", 7))}
    assert hr.pack(["a", "b", "c"], rows, 8) == [["a", "b"], ["c"]]


def test_window_batch_masks_only_window_after_shift():
    stub = types.SimpleNamespace(block=1, dtype=torch.float32,
                                 device=torch.device("cpu"), noise_std=0.0)
    length, hidden = 12, 4
    p = {"token_ids": torch.arange(length),
         "hidden_states": torch.randn(length, 4, hidden)}
    r = row(length=length, prompt=3)
    batch = hr.Drafter.batch(stub, [(p, r, 10, 5, 8)])
    mask = batch["loss_mask"].flatten().tolist()
    # shift_batch drops position 0: absolute positions 5..7 -> indices 4..6.
    assert [i for i, v in enumerate(mask) if v] == [4, 5, 6]
    assert batch["input_ids"].shape[-1] == 9


def test_memorise_generator_and_codes_paths_train():
    drafter = StubDrafter()
    keys = [f"k{i}" for i in range(4)]
    rows = {k: row(length=20, key=k) for k in keys}
    payloads = {k: {"w": torch.rand(20), "hidden_states": torch.randn(20, 4, 3)}
                for k in keys}
    arch = Architecture(kind="core", encoder_hidden=8, example_dim=6, condition_dim=5,
                        descriptor_dim=3, decoder_width=7, residual_blocks=1)
    for kind in ("codes", "generator"):
        torch.manual_seed(0)
        generator = CompactLoRAGenerator(9, SHAPES, RANK, arch, 8)
        generator.load_static(start_factors())
        for prm in (*generator.static_a.values(), *generator.static_b.values()):
            prm.requires_grad_(False)
        codes = hr.FreeCodes(4, 5) if kind == "codes" else None
        summaries = hr.summary_tensor(payloads, rows, keys, "cpu")
        _, history = hr.memorise(drafter, payloads, rows, keys, kind=kind,
                                 generator=generator, codes=codes, updates=40,
                                 batch_size=4, lr=1e-2, seed=0, summaries=summaries,
                                 log=lambda *_: None)
        assert history[-1] < history[0]
        f = hr.sample_factors(generator, [0, 2], kind=kind, codes=codes,
                              summaries=summaries)
        assert f["q_proj"][0].shape == (2, RANK, SHAPES["q_proj"][0])
        assert all(not p.grad is None or not p.requires_grad
                   for p in generator.static_a.values())
        torch.testing.assert_close(generator.static_a["q_proj"],
                                   start_factors()["q_proj"][0])


def test_memorise_static_baseline_lowers_loss():
    drafter = StubDrafter()
    keys = ["a", "b"]
    rows = {k: row(length=20, key=k) for k in keys}
    payloads = {k: {"w": torch.rand(20)} for k in keys}
    _, history = hr.memorise(drafter, payloads, rows, keys, kind="static",
                             start=start_factors(), updates=30, batch_size=2,
                             lr=1e-2, seed=0, log=lambda *_: None)
    assert history[-1] < history[0]


class DictStates:
    def __init__(self, payloads):
        self.payloads = payloads

    def prefetch(self, keys):
        pass

    def get(self, key):
        return self.payloads[key]


def test_cut_summary_reads_prefix_or_prompt_only():
    r = row(length=30, prompt=5)
    states = torch.arange(30 * 4 * 2, dtype=torch.float).view(30, 4, 2)
    p = {"hidden_states": states}
    vector, n = hr.cut_summary(p, r, 10, prefix=True)
    torch.testing.assert_close(vector, states[14, :-1].flatten())
    assert n == 15
    vector, n = hr.cut_summary(p, r, 10, prefix=False)
    torch.testing.assert_close(vector, states[4, :-1].flatten())
    assert n == 5
    import random as _random
    rng = _random.Random(0)
    cuts = {hr.sample_cut(r, rng, granularity=4, p_zero=0.3, min_scored=8)
            for _ in range(200)}
    assert 0 in cuts and max(cuts) <= 25 - 8 and all(c % 4 == 0 for c in cuts)


@pytest.mark.parametrize("prefix", [True, False])
def test_train_refresh_lowers_loss_and_resumes(tmp_path, prefix):
    drafter = StubDrafter()
    keys = [f"k{i}" for i in range(6)]
    rows = {k: row(length=40, key=k) for k in keys}
    payloads = {k: {"w": torch.rand(40), "hidden_states": torch.randn(40, 4, 3)}
                for k in keys}
    arch = Architecture(kind="core", freeze_static=True, encoder_hidden=8,
                        example_dim=6, condition_dim=5, descriptor_dim=3,
                        decoder_width=7, residual_blocks=1)
    torch.manual_seed(0)
    generator = CompactLoRAGenerator(9, SHAPES, RANK, arch, 8)
    generator.load_static(start_factors())
    ckpt = tmp_path / "g.pt"
    history = hr.train_refresh(drafter, DictStates(payloads), rows, keys, generator,
                               prefix=prefix, updates=30, batch_size=3, lr=1e-2,
                               seed=0, window=16, granularity=4, warmup=1,
                               log=lambda *_: None, checkpoint=ckpt,
                               checkpoint_every=10)
    assert history[-1] < history[0] and ckpt.exists()
    again = hr.train_refresh(drafter, DictStates(payloads), rows, keys, generator,
                             prefix=prefix, updates=30, batch_size=3, lr=1e-2,
                             seed=0, window=16, granularity=4, warmup=1,
                             log=lambda *_: None, checkpoint=ckpt)
    assert again == history  # resumed at the end: nothing more to do
    records = hr.refresh_records(drafter, payloads["k0"], rows["k0"], generator,
                                 name="gen", prefix=prefix, cuts=[0, 8], window=16)
    assert {(r["t"], r["window"]) for r in records} == {(0, "score"), (0, "next"),
                                                        (8, "score"), (8, "next")}


def test_domain_mean_factors_average_delta_w():
    fs = [start_factors(seed) for seed in range(3)]
    mean = hr.domain_mean_factors(fs)
    for name in SHAPES:
        expected = sum(b @ a for a, b in (f[name] for f in fs)) / 3
        a, b = mean[name]
        torch.testing.assert_close(b @ a, expected)


def test_vicreg_terms_penalise_collapse():
    torch.manual_seed(0)
    collapsed = torch.ones(512, 4) + 1e-3 * torch.randn(512, 4)
    spread = torch.randn(512, 4)
    assert hr.vicreg_terms(collapsed) > hr.vicreg_terms(spread)


@pytest.mark.parametrize("option", [{"reader_steps": 2, "reader_until": 5},
                                    {"vicreg": 0.1}, {"advantage": 1.0}])
def test_train_refresh_variants_run_and_learn(option):
    drafter = StubDrafter()
    keys = [f"k{i}" for i in range(6)]
    rows = {k: row(length=40, key=k, domain=("math", "code")[i % 2])
            for i, k in enumerate(keys)}
    payloads = {k: {"w": torch.rand(40), "hidden_states": torch.randn(40, 4, 3)}
                for k in keys}
    arch = Architecture(kind="core", freeze_static=True, dynamic_rank=1,
                        encoder_hidden=8, example_dim=6, condition_dim=5,
                        descriptor_dim=3, decoder_width=7, residual_blocks=1)
    torch.manual_seed(0)
    generator = CompactLoRAGenerator(9, SHAPES, RANK, arch, 8)
    generator.load_static(start_factors())
    history = hr.train_refresh(drafter, DictStates(payloads), rows, keys, generator,
                               prefix=False, updates=25, batch_size=4, lr=1e-2,
                               seed=0, window=16, granularity=4, warmup=1,
                               log=lambda *_: None, **option)
    assert history[-1] < history[0]
    records, stats = hr.generator_probe(drafter, payloads, rows, generator,
                                        name="gen", prefix=False, window=16)
    assert {r["adapter"] for r in records} == {"gen", "gen_dommean"}
    assert stats["rows"] == 6 and 0 <= stats["domain_probe_accuracy"] <= 1
