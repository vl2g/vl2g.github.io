"""Configuration loading, schema validation and experiment resolution.

All four YAML files are validated with ``extra="forbid"`` so a typo fails at load
time. Invariants of the frozen protocol are enforced here rather than trusted:
P0 must be a no-op, decoding must be greedy, the selection split must be
validation, and training must never reference a protected split.

Python 3.9 compatible (pydantic evaluates annotations at runtime, hence
``Optional``/``List``/``Dict`` instead of PEP 604 unions in the models).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from hexad_ocr.utils.io_utils import load_yaml

PROFILE_STEPS = ("deskew", "denoise", "contrast")
PREPROCESSING_PROFILES = ("P0", "P1")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


# ---------------------------------------------------------------- config.yaml
class ProjectCfg(_Strict):
    name: str
    output_root: str
    seed: int
    log_level: str


class DataCfg(_Strict):
    image_root: str
    gt_root: str
    sheet_manifest: Optional[str]
    image_manifest: Optional[str]
    sides: List[str]
    image_extensions: List[str]
    protected_splits: List[str]
    sample_seed: int

    @field_validator("sides")
    @classmethod
    def _unique_sides(cls, v: List[str]) -> List[str]:
        if not v or len(set(v)) != len(v):
            raise ValueError("sides must be a non-empty list of unique labels")
        return v


class GroundTruthCfg(_Strict):
    question_key: str
    answer_key: str
    empty_answer_tokens: List[str]


class PromptCfg(_Strict):
    path: str
    version: str
    expected_sha256: Optional[str]
    placeholder_marker: str
    side_labels: Dict[str, str]
    system_message: Optional[str]


class ImageInputCfg(_Strict):
    min_pixels: int
    max_pixels: int

    @model_validator(mode="after")
    def _order(self) -> "ImageInputCfg":
        if not 0 < self.min_pixels <= self.max_pixels:
            raise ValueError("image_input requires 0 < min_pixels <= max_pixels")
        return self


class ProfileCfg(_Strict):
    deskew: bool
    denoise: bool
    contrast: bool


class DeskewCfg(_Strict):
    work_long_side: int
    max_angle_deg: float
    coarse_step_deg: float
    fine_step_deg: float
    min_angle_deg: float


class DenoiseCfg(_Strict):
    method: Literal["median"]
    median_ksize: int


class ContrastCfg(_Strict):
    method: Literal["clahe"]
    clip_limit: float
    tile_grid_size: int


class PreprocessingCfg(_Strict):
    profiles: Dict[str, ProfileCfg]
    deskew: DeskewCfg
    denoise: DenoiseCfg
    contrast: ContrastCfg

    @model_validator(mode="after")
    def _exactly_p0_p1(self) -> "PreprocessingCfg":
        if tuple(sorted(self.profiles)) != PREPROCESSING_PROFILES:
            raise ValueError(f"preprocessing.profiles must be exactly {PREPROCESSING_PROFILES} (the only ablation)")
        p0 = self.profiles["P0"]
        if p0.deskew or p0.denoise or p0.contrast:
            raise ValueError("P0 must apply no external preprocessing")
        return self


class GenerationCfg(_Strict):
    max_new_tokens: int
    do_sample: Literal[False]
    num_beams: Literal[1]
    repetition_penalty: float


class GpusCfg(_Strict):
    ids: List[int]
    strategy: Literal["auto", "data_parallel", "model_parallel"]
    groups_of_2: List[List[int]]
    per_gpu_reserve_gib: float
    inference_headroom_gib: float
    training_headroom_gib: float
    idle_memory_mib: int
    release_timeout_s: float

    @model_validator(mode="after")
    def _exactly_four(self) -> "GpusCfg":
        if len(self.ids) != 4 or len(set(self.ids)) != 4 or any(i < 0 for i in self.ids):
            raise ValueError(f"gpus.ids must list exactly 4 distinct GPU IDs (every VLM experiment uses 4), got {self.ids}")
        flat = [g for pair in self.groups_of_2 for g in pair]
        if any(len(p) != 2 for p in self.groups_of_2) or sorted(flat) != sorted(self.ids):
            raise ValueError("gpus.groups_of_2 must partition gpus.ids into 2 pairs")
        return self


class InferenceCfg(_Strict):
    batch_size: int
    max_task_attempts: int
    max_worker_restarts: int
    worker_backend: Literal["process", "thread"]

    @field_validator("batch_size", "max_task_attempts")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("must be >= 1")
        return v


class OutputSchemaCfg(_Strict):
    version: str
    root_key: str
    question_key: str
    answer_key: str


class PostprocessingCfg(_Strict):
    strip_code_fences: bool
    extract_outer_braces: bool
    unicode_form: Literal["NFC"]
    empty_answer_tokens: List[str]
    answer_separator: str
    repair_json: bool
    salvage_items: bool
    salvage_max_identical_items: int


class NormalizationCfg(_Strict):
    unicode_form: Optional[Literal["NFC", "NFD", "NFKC", "NFKD"]]
    remove_zero_width: bool
    collapse_whitespace: bool


class BootstrapCfg(_Strict):
    n_resamples: int
    confidence: float
    seed: int


class DiagnosticsCfg(_Strict):
    prior_source_split: Literal["train"]
    copy_question_marker: str
    printed_sentence_regex: str

    @field_validator("printed_sentence_regex")
    @classmethod
    def _one_group(cls, v: str) -> str:
        import re

        if re.compile(v).groups < 1:
            raise ValueError("printed_sentence_regex needs a capture group for the printed sentence")
        return v


class EvaluationCfg(_Strict):
    normalization: NormalizationCfg
    failure_policy: Literal["empty_prediction"]
    require_complete: bool
    bootstrap: BootstrapCfg
    diagnostics: DiagnosticsCfg


class RuntimeCfg(_Strict):
    dtype: Literal["float16", "float32"]
    vision_dtype: Literal["float16", "float32"]
    attn_implementation: Literal["sdpa", "eager"]
    sdpa_enable_gqa: bool
    hf_cache_dir: str
    gpu_memory_limit_gib: float
    gpu_lock_path: str
    max_retries: int
    retry_backoff_s: float
    warmup: bool
    deterministic: bool
    cpu_threads: int
    nvidia_smi: str
    driver_lib_dir: str
    preload_driver_libs: List[str]
    environment: Dict[str, str]
    no_proxy_append: List[str]


class BaseCfg(_Strict):
    project: ProjectCfg
    data: DataCfg
    ground_truth: GroundTruthCfg
    prompt: PromptCfg
    image_input: ImageInputCfg
    preprocessing: PreprocessingCfg
    generation: GenerationCfg
    gpus: GpusCfg
    inference: InferenceCfg
    output_schema: OutputSchemaCfg
    postprocessing: PostprocessingCfg
    evaluation: EvaluationCfg
    runtime: RuntimeCfg

    @model_validator(mode="after")
    def _labels_cover_sides(self) -> "BaseCfg":
        missing = [s for s in self.data.sides if s not in self.prompt.side_labels]
        if missing:
            raise ValueError(f"prompt.side_labels lacks side(s) {missing}")
        return self


# ---------------------------------------------------------------- models.yaml
class ModelEntry(_Strict):
    hf_id: str
    revision: str
    family: Literal["qwen2_vl", "qwen2_5_vl", "qwen3_vl"]
    architecture: str
    params_billion: float


class ModelsCfg(_Strict):
    models: Dict[str, ModelEntry]


# ----------------------------------------------------------- experiments.yaml
class ZeroShotCfg(_Strict):
    models: List[str]
    preprocessing: List[str]


class SelectionCfg(_Strict):
    split: Literal["val"]
    preprocessing: str
    metric: Literal["macro_crr", "corpus_crr", "macro_cer", "corpus_cer"]
    require_full_split: bool


class FineTunedCfg(_Strict):
    preprocessing: List[str]
    training_run: Optional[str]


class QueueItem(_Strict):
    experiments: str                      # experiment ID, or zero_shot / fine_tuned / all
    split: Literal["train", "val", "test"] = "val"
    max_sheets: Optional[int] = None


class ExperimentsCfg(_Strict):
    zero_shot: ZeroShotCfg
    model_selection: SelectionCfg
    fine_tuned: FineTunedCfg
    queue: List[QueueItem] = []


# -------------------------------------------------------------- training.yaml
class LoraCfg(_Strict):
    r: int
    alpha: int
    dropout: float
    target_modules_regex: str


class OptimCfg(_Strict):
    epochs: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    lr_scheduler: Literal["cosine", "linear"]
    effective_batch_sheets: int
    max_grad_norm: float


class TrainEvalCfg(_Strict):
    eval_every_steps: int
    val_max_sheets: Optional[int]
    early_stopping_patience: int
    early_stopping_min_delta: float


class TrainingCfg(_Strict):
    train_split: Literal["train"]
    val_split: Literal["val"]
    preprocessing: str
    base_model: Optional[str]
    lora: LoraCfg
    optimization: OptimCfg
    gradient_checkpointing: bool
    max_seq_len: int
    evaluation: TrainEvalCfg
    gpu_memory_limit_gib: float
    master_port: int
    log_every_steps: int


# ------------------------------------------------------------------ bundle
@dataclass
class FullConfig:
    project_root: Path
    config_dir: Path
    base: BaseCfg
    models: ModelsCfg
    experiments: ExperimentsCfg
    training: TrainingCfg
    raw: Dict[str, Any] = field(default_factory=dict)

    def path(self, value: str | Path) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def output_root(self) -> Path:
        return self.path(self.base.project.output_root)

    def effective(self) -> Dict[str, Any]:
        """Validated configuration as plain data (what gets dumped next to results)."""
        return {
            "config": self.base.model_dump(),
            "models": self.models.model_dump(),
            "experiments": self.experiments.model_dump(),
            "training": self.training.model_dump(),
        }


CONFIG_FILES = {"base": "config.yaml", "models": "models.yaml", "experiments": "experiments.yaml", "training": "training.yaml"}


def load_config(config_dir: str | Path, project_root: str | Path, overrides: Optional[Dict[str, Any]] = None) -> FullConfig:
    """Load and validate all config files. ``overrides`` maps file key -> nested dict merged before validation."""
    config_dir, project_root = Path(config_dir), Path(project_root)
    raw = {key: load_yaml(config_dir / name) for key, name in CONFIG_FILES.items()}
    for key, patch in (overrides or {}).items():
        raw[key] = _deep_merge(raw[key], patch)
    cfg = FullConfig(
        project_root=project_root,
        config_dir=config_dir,
        base=BaseCfg(**raw["base"]),
        models=ModelsCfg(**raw["models"]),
        experiments=ExperimentsCfg(**raw["experiments"]),
        training=TrainingCfg(**raw["training"]),
        raw=raw,
    )
    _cross_validate(cfg)
    return cfg


def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _cross_validate(cfg: FullConfig) -> None:
    profiles = set(cfg.base.preprocessing.profiles)
    unknown_models = [m for m in cfg.experiments.zero_shot.models if m not in cfg.models.models]
    if unknown_models:
        raise ValueError(f"experiments.zero_shot.models references unknown model(s) {unknown_models}")
    for where, values in (
        ("zero_shot.preprocessing", cfg.experiments.zero_shot.preprocessing),
        ("fine_tuned.preprocessing", cfg.experiments.fine_tuned.preprocessing),
        ("model_selection.preprocessing", [cfg.experiments.model_selection.preprocessing]),
        ("training.preprocessing", [cfg.training.preprocessing]),
    ):
        bad = [p for p in values if p not in profiles]
        if bad:
            raise ValueError(f"{where} references unknown preprocessing profile(s) {bad}")
    protected = set(cfg.base.data.protected_splits)
    if {cfg.training.train_split, cfg.training.val_split} & protected:
        raise ValueError("training must not use a protected split")
    if cfg.training.base_model is not None and cfg.training.base_model not in cfg.models.models:
        raise ValueError(f"training.base_model {cfg.training.base_model!r} is not in models.yaml")
    reserved = sorted(set(cfg.models.models) & RESERVED_OUTPUT_NAMES)
    if reserved:
        raise ValueError(f"model keys {reserved} collide with reserved output folder names")
    if cfg.training.optimization.effective_batch_sheets < 1:
        raise ValueError("training.optimization.effective_batch_sheets must be >= 1")
    if any(item.split in protected for item in cfg.experiments.queue):
        raise ValueError("experiments.queue must not contain protected splits (test runs are explicit --final runs)")


# ------------------------------------------------------------ experiments
RESERVED_OUTPUT_NAMES = {"audit", "comparison", "selection", "train_prior", "logs", "data_validation", "queue",
                         "predictions", "runs", "training"}  # the last three: historical pre-run-folder layout
_TS = r"\d{8}_\d{6}(?:_\d+)?"


@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    kind: str                     # zero_shot | fine_tuned
    model_key: str                # models.yaml key (base model for fine-tuned)
    preprocessing: str            # P0 | P1
    entry: ModelEntry
    training_run: Optional[str] = None   # "<model_key>/<YYYYMMDD_HHMMSS>" for fine-tuned

    @property
    def model_name(self) -> str:
        """Output folder name: outputs/<model_name>/<YYYYMMDD_HHMMSS>/."""
        if self.kind == "fine_tuned":
            return f"{self.model_key}_ft_{self.training_run.split('/')[1]}"
        return self.model_key


def zero_shot_id(model_key: str, profile: str) -> str:
    return f"zs_{model_key}_{profile}"


def fine_tuned_id(run_id: str, profile: str) -> str:
    model_key, ts = run_id.split("/")
    return f"ft_{model_key}_{ts}_{profile}"


def list_experiments(cfg: FullConfig, training_run: Optional[str] = None) -> List[ExperimentSpec]:
    """All declared experiments. Fine-tuned ones only when a completed training run is resolvable."""
    specs = [
        ExperimentSpec(zero_shot_id(m, p), "zero_shot", m, p, cfg.models.models[m])
        for m in cfg.experiments.zero_shot.models
        for p in cfg.experiments.zero_shot.preprocessing
    ]
    run_id = training_run or cfg.experiments.fine_tuned.training_run
    if run_id is None:
        run_id = _single_completed_training_run(cfg)
    if run_id is not None:
        base_key = training_record(cfg, run_id)["base_model_key"]
        specs += [
            ExperimentSpec(fine_tuned_id(run_id, p), "fine_tuned", base_key, p, cfg.models.models[base_key], run_id)
            for p in cfg.experiments.fine_tuned.preprocessing
        ]
    return specs


def resolve_experiment(cfg: FullConfig, exp_id: str) -> ExperimentSpec:
    for spec in list_experiments(cfg, _run_id_from_exp(exp_id)):
        if spec.exp_id == exp_id:
            return spec
    known = [s.exp_id for s in list_experiments(cfg)]
    raise ValueError(f"Unknown experiment {exp_id!r}. Declared: {known}")


def _run_id_from_exp(exp_id: str) -> Optional[str]:
    import re

    m = re.match(rf"^ft_(.+)_({_TS})_(P\d+)$", exp_id)
    return f"{m.group(1)}/{m.group(2)}" if m else None


def training_dir(cfg: FullConfig, run_id: str) -> Path:
    """Training run folder ``outputs/<model_key>/<YYYYMMDD_HHMMSS>/`` (run_id = "<model_key>/<ts>")."""
    return cfg.output_root / run_id


def training_record(cfg: FullConfig, run_id: str) -> Dict[str, Any]:
    import json

    path = training_dir(cfg, run_id) / "training_record.json"
    if not path.is_file():
        raise FileNotFoundError(f"Training run {run_id!r} has no training_record.json at {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("status") != "completed" or not record.get("merged_model_dir"):
        raise ValueError(f"Training run {run_id!r} is not completed with a merged model (status={record.get('status')})")
    return record


def _single_completed_training_run(cfg: FullConfig) -> Optional[str]:
    root = cfg.output_root
    if not root.is_dir():
        return None
    done = []
    for rec_path in sorted(root.glob("*/*/training_record.json")):
        if rec_path.parent.parent.name in RESERVED_OUTPUT_NAMES:
            continue  # historical pre-run-folder layout (outputs/training/<run>/)
        run_id = f"{rec_path.parent.parent.name}/{rec_path.parent.name}"
        try:
            if training_record(cfg, run_id).get("smoke"):
                continue  # smoke runs are only used when named explicitly
            done.append(run_id)
        except (FileNotFoundError, ValueError):
            continue
    if len(done) > 1:
        raise ValueError(f"Several completed training runs {done}; set experiments.fine_tuned.training_run")
    return done[0] if done else None
