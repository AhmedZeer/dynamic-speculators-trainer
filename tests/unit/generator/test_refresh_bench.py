import random

import pytest
import torch

from speculators.generator import refresh_bench as rb


def make_store():
    store = rb.TokenStore()
    store.add("math-00000/train/0", "math", 10, list(range(10 + 3000)), [0] * 10 + [1] * 3000)
    store.add("code-00000/train/1", "code", 16000, list(range(16300)),
              [0] * 16000 + [1] * 300)
    store.add("chat-00000/train/2", "chat", 20000, list(range(20100)),
              [0] * 20000 + [1] * 100)
    return store.freeze()


def test_training_cut_is_multiple_below_answer_and_fits_cap():
    rng = random.Random(0)
    for _ in range(200):
        c = rb.training_cut(10, 10 + 3000, rng)
        assert c % rb.REFRESH == 0 and 0 <= c < 3000
        assert 10 + c + rb.TRAIN_SPAN <= rb.TRAIN_CAP


def test_training_cut_redraws_to_feasible_and_drops_impossible_rows():
    rng = random.Random(1)
    # prompt 16,000: only c = 0 keeps prompt + c + 256 <= 16,384
    assert {rb.training_cut(16000, 16300, rng) for _ in range(50)} == {0}
    assert rb.training_cut(20000, 20100, rng) is None


def test_training_cut_is_uniform_over_feasible_multiples():
    rng = random.Random(2)
    draws = [rb.training_cut(0, 1024, rng) for _ in range(4000)]
    counts = {c: draws.count(c) for c in (0, 256, 512, 768)}
    assert set(draws) == set(counts)
    assert all(abs(v / 4000 - 0.25) < 0.03 for v in counts.values())


def test_build_cut_rows_ends_and_rowview(tmp_path):
    store = make_store()
    cuts, ends = rb.build_cut_rows(store, sorted(store.meta), seed=0)
    assert "chat-00000/train/2" not in cuts
    for key, c in cuts.items():
        p = store.meta[key]["prompt_length"]
        assert ends[key] == min(p + c + rb.TRAIN_SPAN, store.meta[key]["length"])
    view = rb.RowView(store, ends)
    row = view["math-00000/train/0"]
    assert len(row["input_ids"]) == ends["math-00000/train/0"]
    assert row["input_ids"][:3] == [0, 1, 2] and isinstance(row["input_ids"][0], int)
    store.save(tmp_path / "s.npz")
    again = rb.TokenStore.load(tmp_path / "s.npz")
    assert again.row("code-00000/train/1")["loss_mask"] == store.row(
        "code-00000/train/1")["loss_mask"]


def test_eval_cuts_and_refresh_points():
    meta = {"prompt_length": 100, "length": 100 + 9000}
    assert rb.eval_cuts(meta) == [0, 1024, 2048, 4096, 8192]
    assert rb.eval_cuts(meta, max_len=100 + 4096 + 512) == [0, 1024, 2048, 4096]
    assert rb.refresh_points([0, 1024]) == [0, 256, 1024, 1280]


def test_window_ids_crosses_into_prompt():
    tokens = list(range(1000))
    assert rb.window_ids(tokens, 600, 0, 512) == list(range(88, 600))
    assert rb.window_ids(tokens, 600, 100, 2048) == list(range(0, 700))


def test_feature_table_lookup_roundtrip_and_hash(tmp_path):
    items = [(f"k{i}@{o}", torch.randn(8)) for i in range(3) for o in (0, 256)]
    table = rb.FeatureTable.build(items, {"kind": "test"})
    assert ("k1", 256) in table and ("k1", 512) not in table
    torch.testing.assert_close(table.get("k2", 0), items[4][1].half())
    with pytest.raises(KeyError):
        table.get("k9", 0)
    table.save(tmp_path / "t.pt")
    loaded = rb.FeatureTable.load(tmp_path / "t.pt")
    assert loaded.digest() == table.digest()
    torch.testing.assert_close(loaded.get("k0", 256), table.get("k0", 256))
    saved = torch.load(tmp_path / "t.pt", weights_only=False)
    saved["values"][0, 0] += 1
    torch.save(saved, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="hash"):
        rb.FeatureTable.load(tmp_path / "bad.pt")


def test_big_generator_starts_at_static_path():
    shapes = {"q_proj": (16, 8), "o_proj": (8, 8)}
    static = {n: (torch.randn(4, i), torch.randn(o, 4)) for n, (i, o) in shapes.items()}
    gen = rb.BigGenerator(12, shapes, static, rank=4)
    factors = gen(torch.randn(3, 12), torch.tensor([5, 9, 30]))
    for name, (a, b) in factors.items():
        assert a.shape == (3, 8, shapes[name][0]) and b.shape == (3, shapes[name][1], 8)
        delta = torch.einsum("nor,nri->noi", b, a)
        torch.testing.assert_close(delta[1], static[name][1] @ static[name][0])


def test_representation_measures():
    torch.manual_seed(0)
    rows = [f"r{i}" for i in range(20)]
    base = torch.randn(20, 16)
    assert rb.retrieval_top1(base + 0.01 * torch.randn(20, 16), base, rows, rows) == 1.0
    labels = ["a"] * 10 + ["b"] * 10
    x = torch.randn(20, 4)
    x[:10] += 10
    assert rb.eta_squared(x, labels) > 0.9
    assert rb.kfold_centroid(x, labels) == 1.0
    assert rb.linear_cka(x, 2 * x) == pytest.approx(1.0)
    assert 1.0 <= rb.participation_ratio(torch.randn(50, 5)) <= 5.0


def test_plateau():
    assert not rb.plateaued([1.0 - 0.001 * i for i in range(600)])
    assert rb.plateaued([1.0] * 600)


class FakeDrafter:
    """Loss = mean squared dW applied to a fixed vector, per row target."""

    def __init__(self, shapes):
        self.shapes, self.device = shapes, torch.device("cpu")

    def train(self, mode=True):
        pass

    def batch(self, items, noise=False):
        payload, row, end, lo, hi = items[0]
        return {"target": torch.tensor(float(lo % 7)), "x": torch.ones(16)}

    def forward(self, batch, factors):
        a, b = factors["q_proj"]
        y = (b @ (a @ batch["x"])).mean()
        return (y - batch["target"]) ** 2, {}


class FakeStates:
    def prefetch(self, keys):
        pass

    def get(self, key):
        return {"token_ids": None}


def test_train_cuts_static_generator_and_codes_resume(tmp_path):
    shapes = {"q_proj": (16, 8)}
    static = {"q_proj": (torch.randn(4, 16) * 0.1, torch.zeros(8, 4))}
    store = make_store()
    cuts, ends = rb.build_cut_rows(store, sorted(store.meta), seed=0)
    rows = rb.RowView(store, ends)
    order = sorted(cuts)
    drafter = FakeDrafter(shapes)
    gen = rb.BigGenerator(3, shapes, static, rank=4)
    codes_gen = rb.BigGenerator(3, shapes, static, rank=4)
    from speculators.generator.headroom import FreeCodes
    arms = [
        rb.Arm("f3", start=static, checkpoint=tmp_path / "f3.pt", lr=1e-2),
        rb.Arm("g", generator=gen, inputs=lambda k: (torch.ones(3), 10),
               checkpoint=tmp_path / "g.pt", lr=1e-3,
               dynamics=rb.StaggeredDynamics(gen.inner, 2, 0)),
        rb.Arm("codes", generator=codes_gen, codes=FreeCodes(len(order), 64),
               index={k: i for i, k in enumerate(order)}, lr=1e-3),
    ]
    rb.train_cuts(drafter, FakeStates(), rows, cuts, order, arms, batch_size=2,
                  warmup=1, max_updates=6, checkpoint_every=3, log=lambda *_: None)
    assert [a.progress for a in arms] == [6, 6, 6]
    assert arms[0].history[-1] < arms[0].history[0]
    assert any("dynamics/update_ratio/encoder" in e for e in arms[1].extra)
    again = rb.Arm("f3", start=static, checkpoint=tmp_path / "f3.pt")
    assert again.progress == 6
    torch.testing.assert_close(again.factors()["q_proj"][1], arms[0].factors()["q_proj"][1])
