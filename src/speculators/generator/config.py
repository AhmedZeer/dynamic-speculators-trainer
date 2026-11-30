"""Controls for experiments, independent of completed bank configurations."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_serializer, model_validator

from speculators.bank.config import Settings

Condition = Literal["last", "last_mean", "projected"]
CONDITIONS = ("last", "last_mean", "projected")
ADAPTER_MODULES = (
    "up_proj",
    "down_proj",
    "gate_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)


GeneratorKind = Literal["full", "core", "gates", "perceiver_core"]


class Architecture(Settings):
    encoder_hidden: int = Field(default=512, ge=1)
    example_dim: int = Field(default=128, ge=1)
    condition_dim: int = Field(default=64, ge=1)
    descriptor_dim: int = Field(default=32, ge=1)
    decoder_width: int = Field(default=512, ge=1)
    residual_blocks: int = Field(default=2, ge=1)
    # Next-arms extensions. Defaults reproduce the original generator exactly and
    # are omitted from run identities (see ``architecture_identity``).
    # full: generate every A/B entry (original). core: static A/B, generate an
    # r x r core M(x) with dW = B M(x) A. gates: static A/B, generate r gates
    # s(x) with dW = B diag(s(x)) A. perceiver_core: core head behind a learned
    # cross-attention reader over the last ``summary_tokens`` prompt positions.
    kind: GeneratorKind = "full"
    # Learned scalar gate per module on the dynamic part, initialized at zero
    # (A4: static LoRA + gated dynamic residual).
    dynamic_gate: bool = False
    # Probability of replacing the condition vector by a learned null vector.
    condition_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    # Always use the learned null condition (R05n: extra parameters and steps
    # of the gated arm without any prompt information).
    constant_condition: bool = False
    # M1: keep the compact generator's static A/B fixed at their warm start
    # (static_init), so only the prompt-dependent modulation can lower the loss.
    freeze_static: bool = False
    # Extra rank of a generated, zero-initialised dynamic A/B pair appended to
    # the compact core's factors (widens the adapter beyond the static subspace).
    dynamic_rank: int = Field(default=0, ge=0, le=64)
    # Prompt-token window for perceiver_core summaries (last K positions plus
    # the prompt mean). Zero keeps the original last-token summary.
    summary_tokens: int = Field(default=0, ge=0, le=256)
    perceiver_queries: int = Field(default=16, ge=1)
    perceiver_width: int = Field(default=512, ge=8)
    perceiver_blocks: int = Field(default=2, ge=1)
    perceiver_heads: int = Field(default=8, ge=1)

    @model_validator(mode="after")
    def compatible_kind(self):
        if (self.kind == "perceiver_core") != (self.summary_tokens > 0):
            raise ValueError("perceiver_core requires summary_tokens > 0 and only it")
        if self.dynamic_rank and self.kind != "core":
            raise ValueError("dynamic_rank applies to the core kind")
        if self.freeze_static and self.kind == "full":
            raise ValueError("freeze_static applies to core/gates/perceiver_core")
        if self.dynamic_gate and self.kind == "full":
            raise ValueError("dynamic_gate applies to core/gates/perceiver_core")
        if self.perceiver_width % self.perceiver_heads:
            raise ValueError("perceiver_width must be divisible by perceiver_heads")
        return self

    @model_serializer(mode="wrap")
    def _omit_default_extensions(self, handler):
        """Keep dumps (and so run identities) of pre-existing configs unchanged."""
        values = handler(self)
        for key, default in ARCHITECTURE_DEFAULTS.items():
            if values.get(key) == default:
                values.pop(key, None)
        if self.kind != "perceiver_core":
            for key in PERCEIVER_FIELDS:
                values.pop(key, None)
        return values


ARCHITECTURE_DEFAULTS = {
    "kind": "full",
    "dynamic_gate": False,
    "condition_dropout": 0.0,
    "constant_condition": False,
    "freeze_static": False,
    "dynamic_rank": 0,
    "summary_tokens": 0,
}
PERCEIVER_FIELDS = (
    "perceiver_queries", "perceiver_width", "perceiver_blocks", "perceiver_heads"
)


class Optimization(Settings):
    loss_fn: str | None = None  # None inherits the bank's drafter loss.
    lr: float = Field(default=1e-4, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    max_grad_norm: float = Field(default=0.85, gt=0)
    warmup_updates: int = Field(default=0, ge=0)
    conditioning_epochs: int = Field(default=5, ge=1)
    pretraining_updates: int = Field(default=1000, ge=1)
    pretraining_validation_interval: int = Field(default=250, ge=1)
    episodes_per_update: int = Field(default=4, ge=1)
    adaptation_epochs: Literal[1] = 1
    checkpoint_interval: int = Field(default=100, ge=1)
    log_interval: int = Field(default=10, ge=1)
    token_budget: int = Field(default=8192, ge=2)
    # Per-group learning-rate multiplier for the reading side of the generator
    # (encoder/perceiver, set pooling, condition MLP, decoder trunk, null
    # condition). Heads and static factors keep the base rate. 1.0 = original.
    encoder_lr_scale: float = Field(default=1.0, gt=0)

    @model_serializer(mode="wrap")
    def _omit_default_extensions(self, handler):
        values = handler(self)
        if values.get("encoder_lr_scale") == 1.0:
            values.pop("encoder_lr_scale", None)
        return values


class Context(Settings):
    min_examples: int = Field(default=1, ge=1)
    max_examples: int = Field(default=8, ge=1, le=8)
    evaluation_sizes: list[int] = Field(default_factory=lambda: [1, 4, 8])

    @model_validator(mode="after")
    def compatible(self):
        if self.min_examples > self.max_examples:
            raise ValueError("min_examples exceeds max_examples")
        sizes = self.evaluation_sizes
        if not sizes or len(set(sizes)) != len(sizes):
            raise ValueError("Evaluation context sizes must be nonempty and unique")
        if min(sizes) < self.min_examples or max(sizes) > self.max_examples:
            raise ValueError("Evaluation sizes must be within the context range")
        return self


class Heatmap(Settings):
    strides: list[int] = Field(default_factory=lambda: [10, 20, 30])
    seed_groups: list[list[int]] = Field(
        default_factory=lambda: [[42], [43], [44], [42, 44], [43, 42], [42, 43, 44]]
    )

    @model_validator(mode="after")
    def unique(self):
        if not self.strides or min(self.strides) < 1:
            raise ValueError("Strides must be positive")
        if len(set(self.strides)) != len(self.strides):
            raise ValueError("Duplicate strides")
        groups = [tuple(sorted(g)) for g in self.seed_groups]
        if not groups or len(set(groups)) != len(groups):
            raise ValueError("Seed groups must be nonempty and distinct")
        if any(not g or len(set(g)) != len(g) for g in groups):
            raise ValueError("Each seed group must be nonempty and unique")
        return self


class WandbSettings(Settings):
    layout: Literal["legacy", "sections"] = "legacy"
    pretraining_project: str = "eagle3-generator-pretraining"
    enabled: bool = False
    mode: Literal["online", "offline"] = "offline"
    entity: str | None = None
    group: str | None = None
    name_prefix: str = ""
    log_interval: int = Field(default=1, ge=1)
    upload_artifacts: bool = False
    projects: dict[Literal["conditioning", "heatmap", "adaptation"], str] = Field(
        default_factory=lambda: {
            "conditioning": "eagle3-generator-conditioning",
            "heatmap": "eagle3-generator-heatmap",
            "adaptation": "eagle3-generator-adaptation",
        }
    )

    @model_validator(mode="after")
    def distinct_projects(self):
        if set(self.projects) != {"conditioning", "heatmap", "adaptation"}:
            raise ValueError("Provide a W&B project for each of the three experiments")
        names = [name.strip() for name in self.projects.values()]
        if not all(names) or len(set(names)) != len(names):
            raise ValueError("W&B project names must be nonempty and different")
        self.projects = dict(zip(self.projects, names, strict=True))
        self.pretraining_project = self.pretraining_project.strip()
        if not self.pretraining_project or self.pretraining_project in names:
            raise ValueError("Pretraining requires its own nonempty W&B project")
        return self


class ExperimentConfig(Settings):
    bank_config: Path
    additional_bank_configs: list[Path] = Field(default_factory=list)
    pretraining_subsets: list[str] | Literal["all"] | None = None
    # Explicit mixed experiment membership, including adaptation-role subsets.
    # Separate from pretraining_subsets, whose bank-only restriction stays intact.
    experiment_subsets: list[str] | None = None
    activation_local_dir: Path | None = None
    output_root: Path = Path("output/generator-math")
    staging_dir: Path = Path("/tmp/speculators-generator")  # noqa: S108
    conditioning_subset: str = "math-00001"
    bank_subset: str = "math-00000"
    transfer_seed: int = 42
    condition: Condition | None = None
    pretrained_checkpoint: Path | None = None
    seed: int = 42
    n_workers: int = Field(default=1, ge=1)
    heatmap_n_workers: int = Field(default=4, ge=1)
    device: str = "cuda"
    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    factor_cache_mib: int = Field(default=256, ge=0)
    preprocessing_workers: int = Field(default=4, ge=1)
    activation_cache_gib: float = Field(default=64, ge=0)
    activation_cache_reserve_gib: float = Field(default=8, ge=0)
    activation_prefetch_workers: int = Field(default=2, ge=1)
    architecture: Architecture = Field(default_factory=Architecture)
    target_modules: list[str] | None = None
    generator_dtype: Literal["float32", "bfloat16"] = "float32"
    generator_batching: bool = False
    # Training-dynamics metrics (run plan §4). None disables them. Metric
    # settings never change training and are excluded from run identities.
    dynamics_interval: int | None = Field(default=None, ge=1)
    # A4 warm start: a finished static-LoRA checkpoint (factor_parameters keys)
    # copied into the compact generator's static A/B before training.
    static_init: dict[str, str] | None = None
    probe_examples_per_domain: int = Field(default=40, ge=8)
    optimization: Optimization = Field(default_factory=Optimization)
    context: Context = Field(default_factory=Context)
    heatmap: Heatmap = Field(default_factory=Heatmap)
    wandb: WandbSettings = Field(default_factory=WandbSettings)

    @model_serializer(mode="wrap")
    def _omit_default_metric_settings(self, handler):
        values = handler(self)
        if "training_subset_limit" in values and values["training_subset_limit"] is None:
            values.pop("training_subset_limit")
        if values.get("static_init") is None:
            values.pop("static_init", None)
        if values.get("dynamics_interval") is None:
            values.pop("dynamics_interval", None)
            values.pop("probe_examples_per_domain", None)
        return values

    @model_validator(mode="after")
    def valid_target_modules(self):
        if self.target_modules is not None and (
            not self.target_modules
            or len(set(self.target_modules)) != len(self.target_modules)
            or not set(self.target_modules) <= set(ADAPTER_MODULES)
        ):
            raise ValueError("Choose unique, supported LoRA target modules")
        return self

    @model_validator(mode="after")
    def separate_subsets(self):
        if self.experiment_subsets is not None and (
            not self.experiment_subsets
            or len(set(self.experiment_subsets)) != len(self.experiment_subsets)
            or self.pretraining_subsets is not None
        ):
            raise ValueError(
                "Use unique experiment_subsets separately from pretraining_subsets"
            )
        if self.conditioning_subset == self.bank_subset:
            raise ValueError("Conditioning/adaptation and bank subsets must differ")
        if isinstance(self.pretraining_subsets, list) and (
            not self.pretraining_subsets
            or len(set(self.pretraining_subsets)) != len(self.pretraining_subsets)
        ):
            raise ValueError("Pretraining subsets must be nonempty and unique")
        if (
            self.additional_bank_configs
            and self.pretraining_subsets is None
            and self.experiment_subsets is None
        ):
            raise ValueError("Additional banks require pretraining_subsets")
        return self

    @classmethod
    def load(cls, path: Path):
        values = yaml.safe_load(path.read_text())
        # Resolve the bank reference relative to the experiment YAML. Output and
        # staging paths retain the repository's working-directory convention.
        bank_path = Path(values["bank_config"])
        if not bank_path.is_absolute():
            values["bank_config"] = path.resolve().parent / bank_path
        values["additional_bank_configs"] = [
            p if p.is_absolute() else path.resolve().parent / p
            for p in map(Path, values.get("additional_bank_configs", []))
        ]
        return cls.model_validate(values)
