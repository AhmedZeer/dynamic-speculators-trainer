"""Set-conditioned full-factor hypernetwork and differentiable LoRA injection."""

import math

import torch
from torch import nn
from torch.nn import functional

from speculators.generator.config import Architecture

SUMMARY_NDIM = 2


class ResidualMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.net(x)


class LoRAGenerator(nn.Module):
    """Permutation-invariant context encoder, one A/B pair per projection."""

    def __init__(
        self,
        input_dim,
        shapes,
        rank,
        architecture=None,
        max_examples=8,
        *,
        feedback_dim=0,
    ):
        super().__init__()
        cfg = architecture or Architecture()
        if cfg.kind != "full":
            raise ValueError("Use build_generator for compact generator kinds")
        self.shapes, self.rank, self.max_examples = shapes, rank, max_examples
        self.condition_dropout = cfg.condition_dropout
        self.force_null = cfg.constant_condition
        if self.condition_dropout or cfg.constant_condition:
            self.null_condition = nn.Parameter(torch.zeros(cfg.condition_dim))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + 1, cfg.encoder_hidden),
            nn.GELU(),
            nn.Linear(cfg.encoder_hidden, cfg.example_dim),
            nn.LayerNorm(cfg.example_dim),
        )
        self.condition = nn.Sequential(
            nn.Linear(2 * cfg.example_dim + 1, cfg.example_dim),
            nn.GELU(),
            nn.Linear(cfg.example_dim, cfg.condition_dim),
        )
        self.module_embedding = nn.Embedding(len(shapes), cfg.descriptor_dim)
        self.layer_embedding = nn.Embedding(1, cfg.descriptor_dim)
        self.feedback_dim = feedback_dim
        if feedback_dim:
            self.feedback_encoder = nn.Linear(
                feedback_dim, cfg.condition_dim, bias=False
            )
            nn.init.zeros_(self.feedback_encoder.weight)
        self.decoder = nn.Sequential(
            nn.Linear(cfg.condition_dim + 2 * cfg.descriptor_dim, cfg.decoder_width),
            nn.GELU(),
            *(ResidualMLP(cfg.decoder_width) for _ in range(cfg.residual_blocks)),
        )
        self.heads = nn.ModuleDict()
        for name, (in_features, out_features) in shapes.items():
            self.heads[name] = nn.ModuleDict(
                {
                    "A": nn.Linear(cfg.decoder_width, rank * in_features),
                    "B": nn.Linear(cfg.decoder_width, out_features * rank),
                }
            )
            for head in self.heads[name].values():
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            nn.init.kaiming_uniform_(
                self.heads[name]["A"].bias.view(rank, in_features), a=math.sqrt(5)
            )

    def forward(self, summaries, lengths, feedback=None):
        encoded = self.encode_examples(summaries, lengths)
        condition = self.condition(self.pool_examples(encoded))
        return self.decode_factors(drop_condition(self, condition), feedback)

    def encode_examples(self, summaries, lengths):
        count = summaries.shape[0]
        if summaries.ndim != SUMMARY_NDIM or not 1 <= count <= self.max_examples:
            raise ValueError(f"Expected 1–{self.max_examples} conditioning examples")
        if lengths.shape != (count,) or torch.any(lengths <= 0):
            raise ValueError("Each conditioning example needs a positive prompt length")
        dtype = self.encoder[0].weight.dtype
        return self.encoder(
            torch.cat(
                [summaries.to(dtype), lengths.float().log1p().to(dtype).unsqueeze(-1)],
                dim=-1,
            )
        )

    @staticmethod
    def pool_examples(encoded):
        return torch.cat(
            [
                encoded.mean(0),
                encoded.std(0, correction=0),
                encoded.new_tensor([math.log1p(len(encoded))]),
            ]
        )

    def forward_cohorts(self, contexts, feedback=None):
        """Batch independent variable-sized sets; never pool across cohorts."""
        if not contexts:
            raise ValueError("At least one conditioning cohort is required")
        # Encode each set with its own size validation, then batch the large
        # shared condition/decoder/factor-head operations across all cohorts.
        pooled = torch.stack(
            [
                self.pool_examples(self.encode_examples(summaries, lengths))
                for summaries, lengths in contexts
            ]
        )
        return self.decode_factors(
            drop_condition(self, self.condition(pooled)), feedback
        )

    def decode_factors(self, condition, feedback):
        leading = condition.shape[:-1]
        if self.feedback_dim:
            if feedback is None or feedback.shape != (*leading, self.feedback_dim):
                raise ValueError("Feedback generator requires a causal feedback vector")
            condition = condition + self.feedback_encoder(feedback.to(condition))
        elif feedback is not None:
            raise ValueError("This generator was trained without feedback inputs")
        result = {}
        for index, (name, (in_features, out_features)) in enumerate(
            self.shapes.items()
        ):
            descriptor = torch.cat(
                [
                    condition,
                    self.module_embedding.weight[index].expand(*leading, -1),
                    self.layer_embedding.weight[0].expand(*leading, -1),
                ],
                dim=-1,
            )
            decoded = self.decoder(descriptor)
            result[name] = (
                self.heads[name]["A"](decoded).view(*leading, self.rank, in_features),
                self.heads[name]["B"](decoded).view(*leading, out_features, self.rank),
            )
        return result


def drop_condition(generator, condition):
    """Condition dropout (classifier-free style) and forced null conditioning.

    Training replaces each cohort's condition by a learned null vector with
    probability ``condition_dropout``; ``generator.force_null`` replaces all of
    them (the null-condition control at evaluation).
    """
    if not getattr(generator, "condition_dropout", 0.0) and not getattr(
        generator, "force_null", False
    ):
        return condition
    null = getattr(generator, "null_condition", None)
    if null is None:
        null = condition.new_zeros(condition.shape[-1])
    null = null.to(condition).expand_as(condition)
    if generator.force_null:
        return null
    if not generator.training:
        return condition
    keep = (
        torch.rand(condition.shape[:-1], device=condition.device)
        >= generator.condition_dropout
    ).unsqueeze(-1)
    return torch.where(keep, condition, null)


class AdapterLinear(nn.Module):
    """Ordinary LoRA parameters can be substituted by torch.func.functional_call."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        # Both generated and directly optimized factors use float32 optimizer
        # state, while autocast handles the frozen drafter's compute precision.
        self.a = nn.Parameter(
            torch.empty(
                rank, base.in_features, device=base.weight.device, dtype=torch.float32
            )
        )
        self.b = nn.Parameter(
            torch.zeros(
                base.out_features, rank, device=base.weight.device, dtype=torch.float32
            )
        )
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * functional.linear(
            functional.linear(self.dropout(x), self.a), self.b
        )


def install_adapters(model, rank, alpha, dropout, *, target_modules=None):
    """Install one adapter per selected projection in the single-layer drafter."""
    selected = set(
        target_modules if target_modules is not None else ("o_proj", "v_proj")
    )
    # Validate all selections before mutating the model.
    matches = {name: [] for name in selected}
    for path, layer in model.named_modules():
        name = path.rsplit(".", 1)[-1]
        if name in matches:
            matches[name].append((path, layer))
    if not selected or any(
        len(items) != 1 or not isinstance(items[0][1], nn.Linear)
        for items in matches.values()
    ):
        raise ValueError("Expected exactly one linear layer per selected projection")
    model.requires_grad_(False)
    paths = {}
    for path, layer in list(model.named_modules()):
        name = path.rsplit(".", 1)[-1]
        if name not in selected:
            continue
        parent, _, child = path.rpartition(".")
        setattr(
            model.get_submodule(parent),
            child,
            AdapterLinear(layer, rank, alpha, dropout),
        )
        paths[name] = path
    return dict(sorted(paths.items()))


def factor_parameters(paths, factors):
    return {
        f"{paths[name]}.{suffix}": tensor
        for name, pair in factors.items()
        for suffix, tensor in zip(("a", "b"), pair, strict=True)
    }


def detached_factors(factors):
    """Leaf adapters collect per-microbatch gradients without retaining graphs."""
    return {
        name: tuple(value.detach().requires_grad_(True) for value in pair)
        for name, pair in factors.items()
    }


def backward_factors(generated, leaves):
    """Apply accumulated adapter derivatives to the generator exactly once."""
    values, gradients = [], []
    for name, pair in generated.items():
        for value, leaf in zip(pair, leaves[name], strict=True):
            # Frozen factors (e.g. a fixed static B) carry no graph to extend.
            if leaf.grad is not None and value.requires_grad:
                values.append(value)
                gradients.append(leaf.grad)
    if not values:
        raise ValueError("Drafter produced no gradients for generated LoRA factors")
    torch.autograd.backward(values, gradients)


def factor_loss(generated, target):
    """Equal weight for each saved A/B factor; no gauge alignment or conversion."""
    return torch.stack(
        [
            functional.l1_loss(value.float(), reference.to(value).float())
            for name, pair in generated.items()
            for value, reference in zip(pair, target[name], strict=True)
        ]
    ).mean()


def build_generator(input_dim, shapes, rank, architecture=None, max_examples=8, *,
                    feedback_dim=0):
    """Construct the generator variant named by ``architecture.kind``."""
    architecture = architecture or Architecture()
    if architecture.kind == "full":
        return LoRAGenerator(input_dim, shapes, rank, architecture, max_examples,
                             feedback_dim=feedback_dim)
    from speculators.generator.compact import CompactLoRAGenerator  # noqa: PLC0415

    return CompactLoRAGenerator(input_dim, shapes, rank, architecture, max_examples,
                                feedback_dim=feedback_dim)


def cast_generator(generator, dtype):
    """Move to a dtype while keeping compact static factors/heads in float32."""
    generator = generator.to(dtype=dtype)
    if hasattr(generator, "fp32_static_"):
        generator.fp32_static_()
    return generator
