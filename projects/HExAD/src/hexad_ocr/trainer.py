"""LoRA fine-tuning of the zero-shot model selected on validation CER.

Data discipline: gradient updates use the train split only; the validation split
provides the early-stopping/checkpoint-selection loss. The test split cannot be
loaded here (config forbids it, ``build_dataset`` is called without
``allow_protected``).

Training example = the exact inference request (same universal prompt, same
side labels, same image budget, preprocessing profile ``training.preprocessing``)
followed by the assistant target: the GT sheet serialised in the output schema
(``postprocessing.target_json``). Loss is computed on the assistant tokens only.

4 GPUs, always: DDP over model replicas chosen by the GPU layout (2B/3B: 4 ranks x 1 GPU;
7-8B: 2 ranks x 2 GPUs, each replica split layer-wise over an NVLink pair). The effective
batch (answer sheets per optimizer step) is fixed in config and split across ranks.

V100 specifics: FP16 frozen language model (native, no autocast: same numerics as
inference), FP32 frozen vision encoder (``runtime.vision_dtype``), FP32 LoRA parameters,
GradScaler, gradient checkpointing (no BF16 / FlashAttention on sm_70).

Run folder ``outputs/<model_key>/<YYYYMMDD_HHMMSS>/``: run.json, config_snapshot.yaml,
checkpoints/step-*/ (adapter + optimizer/scheduler/scaler + trainer state, resumable with
``--resume``), merged/ (FP16 merged weights + weights_manifest.json + processor),
training_record.json, train_log.jsonl, logs/rank*.log.jsonl.
"""

from __future__ import annotations

import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from hexad_ocr import run_store
from hexad_ocr.config import load_config
from hexad_ocr.data_loader import build_dataset
from hexad_ocr.experiment_runner import RunContext, get_prompt, latest_selection, now_iso, resolve_layout
from hexad_ocr.inference import build_messages
from hexad_ocr.model_loader import resolve_zero_shot_source, sha256_file
from hexad_ocr.postprocessing import target_json
from hexad_ocr.preprocessing import load_and_preprocess
from hexad_ocr.utils import gpu_utils
from hexad_ocr.utils.io_utils import append_jsonl, dump_json, ensure_dir

ASSISTANT_HEADER = "<|im_start|>assistant\n"
END_OF_TURN = "<|im_end|>"


def resolve_base_model(ctx: RunContext, override: Optional[str]) -> tuple:
    cfg = ctx.cfg
    if override is not None:
        if override not in cfg.models.models:
            raise ValueError(f"--base-model {override!r} is not in models.yaml")
        return override, {"source": "cli_override"}
    if cfg.training.base_model is not None:
        return cfg.training.base_model, {"source": "training.yaml base_model"}
    path = latest_selection(cfg)
    if path is None:
        raise FileNotFoundError(f"No model selection under {cfg.output_root / 'selection'}; run `select-model` first")
    selection = json.loads(path.read_text(encoding="utf-8"))
    return selection["selected_model"], {"source": str(path), "selection": selection}


class ExampleBuilder:
    """Turns an answer sheet into model inputs + labels (prompt tokens masked with -100)."""

    def __init__(self, processor, prompt, cfg):
        self.processor = processor
        self.cfg = cfg
        base = cfg.base
        self.messages = build_messages(prompt, base.data.sides, base.prompt.side_labels, base.prompt.system_message)
        self.prompt_text = processor.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        tok = processor.tokenizer
        self.header_ids = tok.encode(ASSISTANT_HEADER, add_special_tokens=False)
        self.end_id = tok.convert_tokens_to_ids(END_OF_TURN)
        if not self.prompt_text.endswith(ASSISTANT_HEADER):
            raise RuntimeError("Chat template does not end the prompt with the assistant header; label masking unsafe")

    def full_text(self, target: str) -> str:
        msgs = self.messages + [{"role": "assistant", "content": [{"type": "text", "text": target}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        if not text.startswith(self.prompt_text) or target not in text[len(self.prompt_text):]:
            raise RuntimeError("Training text does not extend the inference prompt verbatim")
        return text

    def build(self, sheet, images: list, max_seq_len: int) -> dict:
        import torch

        base = self.cfg.base
        target = target_json(sheet.qa, base.output_schema, base.postprocessing, base.ground_truth.empty_answer_tokens)
        enc = self.processor(text=[self.full_text(target)], images=images, return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        if len(ids) > max_seq_len:
            raise ValueError(f"{sheet.sheet_id}: {len(ids)} tokens > training.max_seq_len={max_seq_len} (never truncated)")
        start = _find_last(ids, self.header_ids)
        if start < 0:
            raise RuntimeError(f"{sheet.sheet_id}: assistant header not found in tokenised example")
        first = start + len(self.header_ids)
        try:
            last = ids.index(self.end_id, first)  # train through the end-of-turn token, nothing after it
        except ValueError as exc:
            raise RuntimeError(f"{sheet.sheet_id}: end-of-turn token missing") from exc
        labels = torch.full_like(enc["input_ids"], -100)
        labels[0, first:last + 1] = enc["input_ids"][0, first:last + 1]
        return {"inputs": enc, "labels": labels, "first": first, "num_tokens": len(ids),
                "num_target_tokens": last + 1 - first}


def target_loss(model, inputs: dict, labels, first: int):
    """Mean token cross-entropy over the assistant span; equals the HF shifted causal-LM loss.

    ``lm_head`` is applied only to positions ``first-1 .. n-2`` (the ones predicting target tokens) instead of the
    whole ~4k-token sequence: the full FP32 logits (151k vocab) do not fit next to training activations on 16 GB.
    Works for every Qwen-VL class (Qwen2-VL has no ``logits_to_keep``)."""
    import torch.nn.functional as F

    hf = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = hf.model(**inputs, use_cache=False).last_hidden_state
    logits = hf.lm_head(hidden[0, first - 1:-1]).float()
    return F.cross_entropy(logits, labels[0, first:].to(logits.device), ignore_index=-100)


def _find_last(seq: list, sub: list) -> int:
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def rank_shard(n_items: int, rank: int, world: int, seed: int, epoch: int) -> list:
    """Indices of this rank's training sheets for an epoch: one seeded shuffle shared by all ranks, then strided.
    Every rank gets the same count (the remainder ``n % world`` is dropped for that epoch) so all ranks take the
    same number of optimizer steps."""
    order = list(range(n_items))
    random.Random(seed + epoch).shuffle(order)
    per_rank = n_items // world
    return order[rank::world][:per_rank]


def micro_batches_per_step(effective_batch_sheets: int, world: int) -> int:
    if effective_batch_sheets % world:
        raise ValueError(f"training.optimization.effective_batch_sheets={effective_batch_sheets} is not divisible by "
                         f"the {world} data-parallel replicas")
    return effective_batch_sheets // world


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def train(ctx: RunContext, *, base_model: Optional[str] = None, resume_dir: Optional[str] = None,
          strategy: Optional[str] = None, max_train_sheets: Optional[int] = None, max_val_sheets: Optional[int] = None,
          max_steps: Optional[int] = None, smoke: bool = False, train_sheet_ids: Optional[list] = None) -> dict:
    """Parent: resolve the 4-GPU layout, create (or resume) the run folder, launch one DDP rank per replica, wait.

    The parent never touches CUDA. It holds the GPU lock (taken by the CLI) for the whole training run. If any rank
    fails, the others are terminated (NCCL would otherwise hang) and the run is marked failed; checkpoints and logs
    stay in the run folder for ``--resume``."""
    import multiprocessing as mp

    cfg, logger, tcfg = ctx.cfg, ctx.logger, ctx.cfg.training
    prompt = get_prompt(ctx)
    if resume_dir is not None:
        run = run_store.open_run(resume_dir)
        if run.meta.get("kind") != "training":
            raise ValueError(f"--resume {run.path} is not a training run")
        model_key, selection_info = run.meta["base_model_key"], run.meta["selection"]
        if base_model is not None and base_model != model_key:
            raise ValueError(f"--resume {run.path} trains {model_key}, not {base_model}")
        limits = run.meta["limits"]
        if run.meta.get("status") == "completed":
            return json.loads((run.path / "training_record.json").read_text(encoding="utf-8"))
    else:
        model_key, selection_info = resolve_base_model(ctx, base_model)
        if train_sheet_ids and not smoke:
            raise ValueError("--train-sheet-ids is for smoke runs only (use --smoke)")
        limits = {"max_train_sheets": max_train_sheets, "max_val_sheets": max_val_sheets, "max_steps": max_steps,
                  "train_sheet_ids": train_sheet_ids}
        run = None
    entry = cfg.models.models[model_key]
    source = resolve_zero_shot_source(entry, cfg.base.runtime.hf_cache_dir)
    layout = resolve_layout(cfg, source, "training", strategy)
    world = layout["replicas"]
    micro = micro_batches_per_step(tcfg.optimization.effective_batch_sheets, world)
    if run is None:
        meta = {"kind": "training", "base_model_key": model_key, "model": source.identity, "selection": selection_info,
                "smoke": smoke, "limits": limits,
                "prompt": {"version": prompt.version, "sha256": prompt.sha256, "template_sha256": prompt.template_sha256,
                           "is_placeholder": prompt.is_placeholder},
                "precision": {"dtype": cfg.base.runtime.dtype, "vision_dtype": cfg.base.runtime.vision_dtype,
                              "lora_dtype": "float32", "quantization": None},
                "git": gpu_utils.git_info(cfg.project_root)}
        run = run_store.create_run(cfg.output_root, model_key, meta, {**cfg.effective(), "command": ctx.command})
    port = tcfg.master_port or _free_port()
    run.add_invocation(ctx.command, gpu_utils.git_info(cfg.project_root), {"stage": "train", "port": port})
    run.update(status="running", layout={k: v for k, v in layout.items() if k != "gpu_snapshot"},
               ddp={"world_size": world, "micro_batches_per_step": micro,
                    "effective_batch_sheets": tcfg.optimization.effective_batch_sheets})
    logger.info("training layout", extra={"event": "train_layout", "strategy": layout["strategy"], "world": world,
                                          "groups": layout["groups"], "run": str(run.path)})
    payload = {"config_dir": str(cfg.config_dir), "project_root": str(cfg.project_root), "run_dir": str(run.path),
               "model_key": model_key, "world": world, "port": port, "micro": micro, "limits": limits, "smoke": smoke,
               "allow_placeholder_prompt": ctx.allow_placeholder_prompt, "command": ctx.command,
               "selection": selection_info}
    mpctx = mp.get_context("spawn")
    procs = []
    for rank, group in enumerate(layout["groups"]):
        proc = mpctx.Process(target=ddp_rank_main, args=(rank, list(group), payload), name=f"ddp-rank-{rank}")
        proc.start()
        procs.append(proc)
    started = time.time()
    failed = None
    try:
        while any(p.is_alive() for p in procs):
            for rank, p in enumerate(procs):
                if p.exitcode not in (None, 0) and failed is None:
                    failed = f"rank {rank} exited with code {p.exitcode}"
            if failed:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        failed = "interrupted"
    finally:
        if failed:
            for p in procs:
                if p.is_alive():
                    p.terminate()
        for p in procs:
            p.join(timeout=120)
            if p.is_alive():
                p.kill()
                p.join(timeout=30)
    codes = [p.exitcode for p in procs]
    if failed is None and any(c != 0 for c in codes):
        failed = f"rank exit codes {codes}"
    record_path = run.path / "training_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {"run_id": run.run_id}
    if failed is None and record.get("status") == "trained":  # all ranks exited: GPUs free, merge on CPU
        logger.info("merging adapter on CPU", extra={"event": "merge_start", "checkpoint": record["best_checkpoint"]})
        merge_started = time.time()
        proc = mpctx.Process(target=merge_main, args=({**payload, "best_checkpoint": record["best_checkpoint"]},),
                             name="lora-merge")
        proc.start()
        proc.join()
        if proc.exitcode == 0:
            record.update(status="completed", ended_at=now_iso(), merged_model_dir=str(run.path / "merged"),
                          merge_seconds=round(time.time() - merge_started, 1))
        else:
            failed = f"CPU merge exited with code {proc.exitcode}"
    status = "completed" if failed is None and record.get("status") == "completed" else (
        "interrupted" if failed == "interrupted" else "failed")
    record.update(status=status, error=failed, rank_exit_codes=codes, wall_s=round(time.time() - started, 1))
    dump_json(record, record_path)
    run.update(status=status, error=failed, merged_model_dir=record.get("merged_model_dir"))
    logger.info("training finished", extra={"event": "train_finished", "status": status, "run": str(run.path),
                                            "error": failed})
    return record


def merge_main(p: dict) -> None:
    """CPU-only process: base model (FP16, as in training) + best LoRA adapter -> merged FP16 weights.

    Runs after every DDP rank has exited, so all 4 GPUs are free. Merging on the training GPUs (inside the NCCL
    process group, next to the cached training memory) stalled on the 8B model; on CPU it is deterministic."""
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch a GPU here
    cfg = load_config(p["config_dir"], p["project_root"])
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from transformers import AutoModelForImageTextToText

    from hexad_ocr.model_loader import load_processor

    torch.set_num_threads(int(cfg.base.runtime.cpu_threads))
    entry = cfg.models.models[p["model_key"]]
    source = resolve_zero_shot_source(entry, cfg.base.runtime.hf_cache_dir)
    dtype = getattr(torch, cfg.base.runtime.dtype)
    model = AutoModelForImageTextToText.from_pretrained(str(source.path), dtype=dtype, low_cpu_mem_usage=True,
                                                        device_map={"": "cpu"})
    lcfg = cfg.training.lora
    model = get_peft_model(model, LoraConfig(r=lcfg.r, lora_alpha=lcfg.alpha, lora_dropout=lcfg.dropout,
                                             target_modules=lcfg.target_modules_regex, bias="none"))
    for name, q in model.named_parameters():
        if "lora_" in name:
            q.data = q.data.float()  # trained in FP32: load the adapter without rounding it to FP16 first
    set_peft_model_state_dict(model, torch.load(Path(p["best_checkpoint"]) / "adapter_state.pt", map_location="cpu"))
    merged = model.merge_and_unload()
    for q in merged.parameters():
        q.data = q.data.to(dtype)
    merged.config.use_cache = True  # disabled for training; inference must use the KV cache
    if getattr(merged.config, "text_config", None) is not None:
        merged.config.text_config.use_cache = True
    merged_dir = ensure_dir(Path(p["run_dir"]) / "merged")
    with _accelerate_without_deepspeed():
        merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
    load_processor(source.path, cfg.base.image_input).save_pretrained(str(merged_dir))
    files = {f.name: {"bytes": f.stat().st_size, "sha256": sha256_file(f)} for f in sorted(merged_dir.glob("*.safetensors"))}
    dump_json({"files": files, "base_model": source.identity, "best_checkpoint": p["best_checkpoint"],
               "merged_on": "cpu", "dtype": cfg.base.runtime.dtype}, merged_dir / "weights_manifest.json")


def ddp_rank_main(rank: int, group: list, p: dict) -> None:
    """One DDP rank = one model replica on ``group`` (1 or 2 physical GPUs, layer-wise split inside the replica).

    LoRA gradients are all-reduced across replicas by ``DistributedDataParallel`` (multi-device module when the
    replica spans 2 GPUs). Non-finite losses: the rank replaces the backward with a zero-gradient pass (keeps DDP's
    collective schedule identical on all ranks), and the whole optimizer step is skipped if any rank saw one."""
    import signal as _signal
    from contextlib import nullcontext
    from datetime import timedelta

    from hexad_ocr.utils.logger import setup_logger

    import faulthandler

    _signal.signal(_signal.SIGINT, _signal.SIG_IGN)  # the parent coordinates shutdown
    faulthandler.register(_signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps all stacks (no ptrace here)
    cfg = load_config(p["config_dir"], p["project_root"])
    tcfg, opt_cfg = cfg.training, cfg.training.optimization
    run = run_store.open_run(p["run_dir"])
    logger = setup_logger(f"hexad_ocr.rank{rank}", run.logs / f"rank{rank}.log.jsonl", cfg.base.project.log_level)
    gpu_utils.setup_runtime(cfg.base.runtime, group)
    gpu_utils.configure_torch(cfg.base.runtime, cfg.base.project.seed)
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    from hexad_ocr.model_loader import apply_precision_policy, build_device_map_kwargs, check_precision, configure_sdpa, load_processor

    world, micro, limits = p["world"], p["micro"], p["limits"]
    preflight = gpu_utils.gpu_preflight(len(group))
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{p['port']}", rank=rank, world_size=world,
                            timeout=timedelta(minutes=60))
    is_main = rank == 0
    ctx = RunContext(cfg, logger, p["command"], allow_placeholder_prompt=p["allow_placeholder_prompt"])
    prompt = get_prompt(ctx)
    entry = cfg.models.models[p["model_key"]]
    source = resolve_zero_shot_source(entry, cfg.base.runtime.hf_cache_dir)

    data_cfg, gt_cfg = cfg.base.data, cfg.base.ground_truth
    train_sheets = build_dataset(data_cfg, gt_cfg, [tcfg.train_split], load_ground_truth=True,
                                 max_sheets_per_split=limits["max_train_sheets"],
                                 sheet_ids=limits.get("train_sheet_ids")).sheets
    val_cap = limits["max_val_sheets"] if limits["max_val_sheets"] is not None else tcfg.evaluation.val_max_sheets
    val_sheets = build_dataset(data_cfg, gt_cfg, [tcfg.val_split], load_ground_truth=True, max_sheets_per_split=val_cap).sheets
    if len(train_sheets) < world or not val_sheets:
        raise ValueError(f"Need >= {world} train and >= 1 val sheets, got {len(train_sheets)} / {len(val_sheets)}")
    if {s.sheet_id for s in train_sheets} & {s.sheet_id for s in val_sheets}:
        raise RuntimeError("train/val overlap")

    configure_sdpa(cfg.base.runtime)
    model = AutoModelForImageTextToText.from_pretrained(
        str(source.path), dtype=getattr(torch, cfg.base.runtime.dtype),
        attn_implementation=cfg.base.runtime.attn_implementation, low_cpu_mem_usage=True,
        **build_device_map_kwargs(len(group), tcfg.gpu_memory_limit_gib))
    if any(q.device.type != "cuda" for q in model.parameters()):
        raise RuntimeError("Some parameters were offloaded to CPU; CPU offload is never allowed")
    apply_precision_policy(model, cfg.base.runtime)
    check_precision(model, cfg.base.runtime)
    processor = load_processor(source.path, cfg.base.image_input)
    builder = ExampleBuilder(processor, prompt, cfg)
    model.config.use_cache = False
    lcfg = tcfg.lora
    model = get_peft_model(model, LoraConfig(r=lcfg.r, lora_alpha=lcfg.alpha, lora_dropout=lcfg.dropout,
                                             target_modules=lcfg.target_modules_regex, bias="none"))
    trainable = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    if not trainable or any(".visual." in n for n, _ in trainable):
        raise RuntimeError(f"LoRA target regex matched {len(trainable)} params (vision params must be frozen)")
    for _, q in trainable:
        q.data = q.data.float()
    if tcfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    params = [q for _, q in trainable]

    class LossModule(torch.nn.Module):
        def __init__(self, peft_model):
            super().__init__()
            self.peft = peft_model

        def forward(self, inputs, labels, first):
            return target_loss(self.peft, inputs, labels, first)

    multi_device = len({q.device for q in params}) > 1
    ddp = DDP(LossModule(model), device_ids=None if multi_device else [0], find_unused_parameters=False)
    input_device = model.get_input_embeddings().weight.device

    per_rank = len(train_sheets) // world
    steps_per_epoch = math.ceil(per_rank / micro)
    total_steps = steps_per_epoch * opt_cfg.epochs
    if limits["max_steps"] is not None:
        total_steps = min(total_steps, limits["max_steps"])
    optimizer = torch.optim.AdamW(params, lr=opt_cfg.learning_rate, weight_decay=opt_cfg.weight_decay)
    sched_fn = get_cosine_schedule_with_warmup if opt_cfg.lr_scheduler == "cosine" else get_linear_schedule_with_warmup
    scheduler = sched_fn(optimizer, int(round(opt_cfg.warmup_ratio * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda")
    state = {"global_step": 0, "epoch": 0, "position": 0, "best_val_loss": None, "best_step": None,
             "evals_without_improvement": 0, "history": [], "stopped_early": False, "skipped_steps": 0}
    ckpt_root = ensure_dir(run.path / "checkpoints")
    latest = _latest_checkpoint(ckpt_root)
    if latest is not None:
        state = json.loads((latest / "trainer_state.json").read_text())
        set_peft_model_state_dict(model, torch.load(latest / "adapter_state.pt", map_location="cpu"))
        for q in params:
            q.data = q.data.float()
        optimizer.load_state_dict(torch.load(latest / "optimizer.pt", map_location="cpu"))
        scheduler.load_state_dict(torch.load(latest / "scheduler.pt"))
        scaler.load_state_dict(torch.load(latest / "scaler.pt"))
        logger.info("training resumed", extra={"event": "train_resumed", "checkpoint": str(latest), "step": state["global_step"]})

    record_path = run.path / "training_record.json"
    if is_main:
        dump_json({"run_id": run.run_id, "status": "running", "smoke": p["smoke"], "base_model_key": p["model_key"],
                   "base_model": source.identity, "selection": p["selection"],
                   "prompt": {"version": prompt.version, "sha256": prompt.sha256, "template_sha256": prompt.template_sha256,
                              "is_placeholder": prompt.is_placeholder},
                   "data": {"train_sheets": len(train_sheets), "val_sheets": len(val_sheets), "per_rank_sheets": per_rank,
                            "dropped_per_epoch": len(train_sheets) - per_rank * world, "train_split": tcfg.train_split,
                            "val_split": tcfg.val_split, "preprocessing": tcfg.preprocessing, **limits},
                   "ddp": {"world_size": world, "micro_batches_per_step": micro, "replica_gpus": group,
                           "multi_device_replica": multi_device,
                           "effective_batch_sheets": opt_cfg.effective_batch_sheets},
                   "training_config": tcfg.model_dump(), "image_input": cfg.base.image_input.model_dump(),
                   "output_schema": cfg.base.output_schema.model_dump(), "seed": cfg.base.project.seed,
                   "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                   "trainable_parameters": sum(q.numel() for q in params), "preflight_rank0": preflight,
                   "environment": gpu_utils.environment_info(cfg.base.runtime), "git": gpu_utils.git_info(cfg.project_root),
                   "started_at": now_iso(), "merged_model_dir": None}, record_path)
    log_path = run.path / "train_log.jsonl"
    pool = ThreadPoolExecutor(max_workers=1)
    dev0 = torch.device("cuda", 0)

    def load(sheet):
        images, _, _ = load_and_preprocess(sheet.side_paths, cfg.base.preprocessing, tcfg.preprocessing)
        return images

    def to_device(enc):
        return {k: v.to(input_device) for k, v in enc.items()}

    def val_loss() -> float:
        ddp.module.eval()
        mine = val_sheets[rank::world]
        total = torch.zeros(2, dtype=torch.float64, device=dev0)
        futures = [pool.submit(load, s) for s in mine[:2]]
        with torch.no_grad():
            for i, sheet in enumerate(mine):
                if i + 2 < len(mine):
                    futures.append(pool.submit(load, mine[i + 2]))
                ex = builder.build(sheet, futures[i].result(), tcfg.max_seq_len)
                loss = target_loss(model, to_device(ex["inputs"]), ex["labels"], ex["first"])
                total[0] += float(loss) * ex["num_target_tokens"]
                total[1] += ex["num_target_tokens"]
        dist.all_reduce(total)
        ddp.module.train()
        return float(total[0] / total[1].clamp(min=1))

    def save_checkpoint(tag: str) -> None:
        if is_main:
            d = ensure_dir(ckpt_root / tag)
            torch.save(get_peft_model_state_dict(model), d / "adapter_state.pt")
            torch.save(optimizer.state_dict(), d / "optimizer.pt")
            torch.save(scheduler.state_dict(), d / "scheduler.pt")
            torch.save(scaler.state_dict(), d / "scaler.pt")
            dump_json(state, d / "trainer_state.json")  # written last: marks the checkpoint complete
        dist.barrier()

    ddp.train()
    start_time, accum, step_loss, step_examples, window_bad, bad_windows = time.perf_counter(), 0, 0.0, 0, False, 0
    try:
        while state["epoch"] < opt_cfg.epochs and state["global_step"] < total_steps and not state["stopped_early"]:
            mine = [train_sheets[i] for i in rank_shard(len(train_sheets), rank, world, cfg.base.project.seed, state["epoch"])]
            pending = mine[state["position"]:]
            futures = [pool.submit(load, s) for s in pending[:2]]
            for j, sheet in enumerate(pending):
                if j + 2 < len(pending):
                    futures.append(pool.submit(load, pending[j + 2]))
                ex = builder.build(sheet, futures[j].result(), tcfg.max_seq_len)
                state["position"] += 1
                end_of_epoch = state["position"] >= len(mine)
                last_micro = accum + 1 >= micro or end_of_epoch
                with (nullcontext() if last_micro else ddp.no_sync()):
                    loss = ddp(to_device(ex["inputs"]), ex["labels"], ex["first"])
                    if torch.isfinite(loss):
                        scaler.scale(loss / micro).backward()
                        step_loss += float(loss.detach())
                        step_examples += 1
                    else:  # zero-gradient backward keeps every rank's DDP collectives in lockstep
                        window_bad = True
                        sum((q * 0).sum() for q in params).backward()
                accum += 1
                if not last_micro:
                    continue
                flag = torch.tensor([1.0 if window_bad else 0.0], device=dev0)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                if flag.item() > 0:
                    optimizer.zero_grad(set_to_none=True)
                    state["skipped_steps"] += 1
                    bad_windows += 1
                    if bad_windows >= 20:
                        raise RuntimeError("20 consecutive optimizer steps with non-finite losses (FP16 overflow?)")
                    grad_norm = float("nan")
                else:
                    bad_windows = 0
                    scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, opt_cfg.max_grad_norm))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                state["global_step"] += 1
                stats = torch.tensor([step_loss, float(step_examples)], dtype=torch.float64, device=dev0)
                dist.all_reduce(stats)
                mean_loss = float(stats[0] / stats[1].clamp(min=1))
                if is_main and (state["global_step"] % tcfg.log_every_steps == 0 or state["global_step"] == 1):
                    append_jsonl({"step": state["global_step"], "epoch": state["epoch"], "train_loss": mean_loss,
                                  "examples": int(stats[1]), "grad_norm": grad_norm, "lr": scheduler.get_last_lr()[0],
                                  "scale": scaler.get_scale(), "skipped": bool(flag.item() > 0),
                                  "elapsed_s": round(time.perf_counter() - start_time, 1),
                                  "peak_memory_rank0": gpu_utils.peak_memory()}, log_path)
                    logger.info("train step", extra={"event": "train_step", "step": state["global_step"],
                                                     "loss": round(mean_loss, 4), "grad_norm": round(grad_norm, 3)})
                accum, step_loss, step_examples, window_bad = 0, 0.0, 0, False
                last_step = state["global_step"] >= total_steps or (end_of_epoch and state["epoch"] + 1 >= opt_cfg.epochs)
                if state["global_step"] % tcfg.evaluation.eval_every_steps == 0 or last_step:
                    vl = val_loss()
                    improved = state["best_val_loss"] is None or vl < state["best_val_loss"] - tcfg.evaluation.early_stopping_min_delta
                    if improved:
                        state.update(best_val_loss=vl, best_step=state["global_step"], evals_without_improvement=0)
                    else:
                        state["evals_without_improvement"] += 1
                    state["history"].append({"step": state["global_step"], "val_loss": vl, "improved": improved})
                    if end_of_epoch:
                        state.update(epoch=state["epoch"] + 1, position=0)
                    save_checkpoint(f"step-{state['global_step']:06d}")
                    if is_main:
                        append_jsonl({"step": state["global_step"], "val_loss": vl, "improved": improved}, log_path)
                    logger.info("validation", extra={"event": "val_loss", "step": state["global_step"],
                                                     "val_loss": round(vl, 4), "best": round(state["best_val_loss"], 4)})
                    if state["evals_without_improvement"] >= tcfg.evaluation.early_stopping_patience:
                        state["stopped_early"] = True
                elif end_of_epoch:
                    state.update(epoch=state["epoch"] + 1, position=0)
                if state["stopped_early"] or state["global_step"] >= total_steps or end_of_epoch:
                    break
        if is_main:  # the merge runs afterwards in a CPU-only process (merging on the training GPUs stalled)
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record.update(status="trained", trained_at=now_iso(), state=state,
                          best_checkpoint=str(ckpt_root / f"step-{state['best_step']:06d}"),
                          train_seconds=round(time.perf_counter() - start_time, 1), peak_memory_rank0=gpu_utils.peak_memory())
            dump_json(record, record_path)
        dist.barrier()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        if dist.is_initialized():
            dist.destroy_process_group()


def _latest_checkpoint(root: Path) -> Optional[Path]:
    ckpts = sorted(p for p in root.glob("step-*") if (p / "trainer_state.json").is_file())
    return ckpts[-1] if ckpts else None


@contextmanager
def _accelerate_without_deepspeed():
    """``save_pretrained`` -> accelerate ``extract_model_from_parallel`` imports deepspeed whenever the package is
    installed; this env's deepspeed crashes on import without a CUDA toolkit (CUDA_HOME). No DeepSpeed engine is
    used here, so the availability probe is disabled for the duration of the save (version-guarded)."""
    import accelerate
    from accelerate.utils import other

    if not hasattr(other, "is_deepspeed_available"):
        raise RuntimeError(f"accelerate {accelerate.__version__}: other.is_deepspeed_available not found; revisit this guard")
    original = other.is_deepspeed_available
    other.is_deepspeed_available = lambda: False
    try:
        yield
    finally:
        other.is_deepspeed_available = original
