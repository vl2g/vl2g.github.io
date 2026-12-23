#!/usr/bin/env python
"""HExAD Qwen-VL OCR benchmark CLI.

Every GPU command (infer, run, run-queue, train) holds an exclusive OS-level lock: one VLM experiment at a time, on
all 4 GPUs. torch is never imported here: workers set CUDA_VISIBLE_DEVICES before CUDA initialises.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hexad_ocr import experiment_runner as runner  # noqa: E402
from hexad_ocr import run_store  # noqa: E402
from hexad_ocr.config import list_experiments, load_config, resolve_experiment  # noqa: E402
from hexad_ocr.data_loader import ProtectedSplitError  # noqa: E402
from hexad_ocr.inference import PromptError  # noqa: E402
from hexad_ocr.utils.gpu_utils import ExperimentLock, ExperimentLockError, GpuAllocationError  # noqa: E402
from hexad_ocr.utils.logger import setup_logger  # noqa: E402

GPU_COMMANDS = ("infer", "run", "run-queue", "train")
STRATEGIES = ("auto", "data_parallel", "model_parallel")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-dir", default=str(PROJECT_ROOT / "configs"))
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("preflight", help="GPU/environment checks on the 4 configured GPUs")
    s = sub.add_parser("validate-data", help="validate dataset (train/val fully; test files only, with --final)")
    s.add_argument("--final", action="store_true", help="also check test image/GT files exist (labels never read)")
    sub.add_parser("list-experiments", help="print the resolved experiment matrix")
    s = sub.add_parser("list-runs", help="run folders (outputs/<model>/<timestamp>/) with status")
    s.add_argument("--kind", choices=["inference", "training"], default=None)

    def common(s, final_help="required for the protected test split"):
        s.add_argument("--final", action="store_true", help=final_help)
        s.add_argument("--allow-placeholder-prompt", action="store_true", help="smoke tests only")
        s.add_argument("--unlock-test", metavar="REASON", default=None,
                       help="re-run a test experiment with changed settings (reason is recorded with the results)")

    for name, help_ in (("infer", "inference into a NEW run folder (or --resume one)"),
                        ("run", "infer + evaluate into a NEW run folder (or --resume one)")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--experiments", nargs="+", default=None, help="experiment IDs, or zero_shot / fine_tuned / all")
        s.add_argument("--split", default="val", choices=["train", "val", "test"])
        s.add_argument("--max-sheets", type=int, default=None, help="seeded per-split cap (smoke runs)")
        s.add_argument("--sheet-ids", nargs="+", default=None)
        s.add_argument("--resume", metavar="RUN_DIR", default=None,
                       help="continue this run folder: skip completed sheets, retry failed ones")
        s.add_argument("--gpu-strategy", choices=STRATEGIES, default=None, help="override gpus.strategy (recorded)")
        common(s)

    for name, help_ in (("postprocess", "fixed postprocessing of a run into a new eval/<timestamp>/ folder"),
                        ("evaluate", "postprocess + CRR/WRR of a run into a new eval/<timestamp>/ folder")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--run", metavar="RUN_DIR", default=None, help="run folder (default: latest matching run)")
        s.add_argument("--experiments", nargs="+", default=None)
        s.add_argument("--split", default="val", choices=["train", "val", "test"])
        s.add_argument("--max-sheets", type=int, default=None)
        s.add_argument("--sheet-ids", nargs="+", default=None)
        common(s)

    s = sub.add_parser("run-queue", help="run experiments.queue sequentially (one experiment at a time, 4 GPUs)")
    s.add_argument("--gpu-strategy", choices=STRATEGIES, default=None)
    s.add_argument("--stop-on-failure", action="store_true")
    s.add_argument("--allow-placeholder-prompt", action="store_true")

    s = sub.add_parser("reference", help="no-vision train-prior reference row (evaluation-only)")
    s.add_argument("--split", default="val", choices=["train", "val", "test"])
    s.add_argument("--max-sheets", type=int, default=None)
    s.add_argument("--sheet-ids", nargs="+", default=None)
    s.add_argument("--final", action="store_true")
    s.add_argument("--unlock-test", metavar="REASON", default=None)

    sub.add_parser("select-model", help="choose the zero-shot model to fine-tune (validation CRR)")

    s = sub.add_parser("train", help="LoRA fine-tuning on 4 GPUs (DDP); train split, validation early stopping")
    s.add_argument("--base-model", default=None, help="override the selection (recorded)")
    s.add_argument("--resume", metavar="RUN_DIR", default=None, help="resume this training run folder")
    s.add_argument("--gpu-strategy", choices=STRATEGIES, default=None)
    s.add_argument("--max-train-sheets", type=int, default=None)
    s.add_argument("--max-val-sheets", type=int, default=None)
    s.add_argument("--max-steps", type=int, default=None)
    s.add_argument("--smoke", action="store_true", help="mark as smoke run (never auto-selected for evaluation)")
    s.add_argument("--train-sheet-ids", nargs="+", default=None, help="smoke runs only: train on these sheets")
    s.add_argument("--allow-placeholder-prompt", action="store_true")

    s = sub.add_parser("compare", help="comparison table (latest evaluated run per experiment) -> outputs/comparison/")
    s.add_argument("--split", default="val", choices=["train", "val", "test"])
    s.add_argument("--max-sheets", type=int, default=None)
    s.add_argument("--sheet-ids", nargs="+", default=None)
    s.add_argument("--runs", nargs="+", default=None, help="explicit run folders instead of the latest per experiment")
    s.add_argument("--final", action="store_true")
    return p


def expand_experiments(cfg, names: list) -> list:
    specs = list_experiments(cfg)
    out = []
    for name in names:
        if name in ("zero_shot", "fine_tuned", "all"):
            out += [s for s in specs if name == "all" or s.kind == name]
        else:
            out.append(resolve_experiment(cfg, name))
    if not out:
        raise ValueError(f"No experiments matched {names}")
    return out


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config_dir, PROJECT_ROOT)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = cfg.output_root / "logs" / "invocations" / f"{stamp}_{args.command}_{os.getpid()}.log.jsonl"
    logger = setup_logger("hexad_ocr", log_file, cfg.base.project.log_level)
    command = [sys.executable, *sys.argv] if argv is None else ["main.py", *argv]
    ctx = runner.RunContext(cfg, logger, command, final=getattr(args, "final", False),
                            allow_placeholder_prompt=getattr(args, "allow_placeholder_prompt", False),
                            unlock_test_reason=getattr(args, "unlock_test", None))
    try:
        if args.command in GPU_COMMANDS:
            with ExperimentLock(cfg.path(cfg.base.runtime.gpu_lock_path), " ".join(command)):
                return _dispatch(args, ctx)
        return _dispatch(args, ctx)
    except (ProtectedSplitError, PromptError, runner.StaleCacheError, runner.IncompleteRunError, ExperimentLockError,
            GpuAllocationError, FileNotFoundError, ValueError) as exc:
        logger.error(str(exc), extra={"event": "error", "error_type": type(exc).__name__})
        return 2


def _print_outcome(o: dict) -> None:
    if o.get("macro_crr") is not None:
        print(f"{o['exp_id']}: sheets={o['num_sheets']} macro_CRR={o['macro_crr']:.2f} macro_WRR={o['macro_wrr']:.2f} "
              f"corpus_CRR={o['corpus_crr']:.2f} corpus_WRR={o['corpus_wrr']:.2f} json_valid={o['json_validity_rate']:.3f} "
              f"status={o['status']} run={o['run_dir']}")
    else:
        print(f"{o['exp_id']}: status={o['status']} run={o['run_dir']}" + (f" error={o['error']}" if o.get("error") else ""))


def _jobs_from_args(args, cfg) -> list:
    if args.resume:
        run = run_store.open_run(args.resume)
        sel = run.meta.get("selection") or {}
        if args.experiments and args.experiments != [run.meta.get("exp_id")]:
            raise ValueError(f"--resume {run.path} holds {run.meta.get('exp_id')}; omit --experiments or match it")
        return [{"spec": resolve_experiment(cfg, run.meta["exp_id"]), "split": sel["split"], "max_sheets": sel["max_sheets"],
                 "sheet_ids": sel["sheet_ids"], "resume_dir": args.resume}]
    if not args.experiments:
        raise ValueError("--experiments is required (or --resume RUN_DIR)")
    return [{"spec": spec, "split": args.split, "max_sheets": args.max_sheets, "sheet_ids": args.sheet_ids}
            for spec in expand_experiments(cfg, args.experiments)]


def _runs_for_stage(args, cfg) -> list:
    if args.run:
        return [run_store.open_run(args.run)]
    if not args.experiments:
        raise ValueError("--run RUN_DIR or --experiments is required")
    tag = runner.selection_tag(args.split, args.max_sheets, args.sheet_ids)
    runs = []
    for spec in expand_experiments(cfg, args.experiments):
        run = run_store.latest_run(cfg.output_root, lambda m, e=spec.exp_id: runner._is_inference_run(m, e, tag))
        if run is None:
            raise FileNotFoundError(f"no run folder for {spec.exp_id} on {tag}; run `infer` first")
        runs.append(run)
    return runs


def _dispatch(args, ctx) -> int:
    cfg = ctx.cfg
    if args.command == "preflight":
        from hexad_ocr.utils import gpu_utils

        gpu_utils.setup_runtime(cfg.base.runtime, cfg.base.gpus.ids)
        print(json.dumps({"nvidia_smi": gpu_utils.nvidia_smi(cfg.base.runtime),
                          "preflight": gpu_utils.gpu_preflight(len(cfg.base.gpus.ids)),
                          "environment": gpu_utils.environment_info()}, indent=2, default=str))
        return 0
    if args.command == "validate-data":
        print(json.dumps(runner.validate_data(ctx), indent=2, ensure_ascii=False, default=str)[:20000])
        return 0
    if args.command == "list-experiments":
        for s in list_experiments(cfg):
            print(f"{s.exp_id:45s} {s.kind:11s} {s.entry.hf_id:32s} {s.preprocessing}")
        return 0
    if args.command == "list-runs":
        for r in run_store.find_runs(cfg.output_root, lambda m: m.get("kind") in ("inference", "training")
                                     and (args.kind is None or m.get("kind") == args.kind)):
            m = r.meta
            print(f"{str(r.path.relative_to(cfg.output_root)):42s} {m.get('kind'):9s} {m.get('exp_id') or m.get('base_model_key', ''):32s} "
                  f"{(m.get('selection') or {}).get('tag', '-'):10s} {m.get('status'):24s} "
                  f"{(m.get('layout') or {}).get('strategy', '-')}")
        return 0
    if args.command == "reference":
        out_dir, block = runner.run_reference(ctx, args.split, max_sheets=args.max_sheets, sheet_ids=args.sheet_ids)
        print(f"{runner.REFERENCE_PRIOR_ID}: sheets={block['num_sheets']} macro_CRR={block['macro_crr']:.2f} "
              f"corpus_CRR={block['corpus_crr']:.2f} macro_WRR={block['macro_wrr']:.2f} -> {out_dir}")
        return 0
    if args.command == "select-model":
        print(json.dumps(runner.select_model(ctx), indent=2, default=str))
        return 0
    if args.command == "train":
        from hexad_ocr.trainer import train

        record = train(ctx, base_model=args.base_model, resume_dir=args.resume, strategy=args.gpu_strategy,
                       max_train_sheets=args.max_train_sheets, max_val_sheets=args.max_val_sheets,
                       max_steps=args.max_steps, smoke=args.smoke, train_sheet_ids=args.train_sheet_ids)
        print(json.dumps({k: record.get(k) for k in ("run_id", "status", "base_model_key", "merged_model_dir")}, indent=2))
        return 0 if record.get("status") == "completed" else 1
    if args.command == "compare":
        out_dir, result = runner.compare(ctx, args.split, max_sheets=args.max_sheets, sheet_ids=args.sheet_ids,
                                         runs=args.runs)
        print((out_dir / "comparison.md").read_text(encoding="utf-8"))
        return 0 if result["experiments"] else 2
    if args.command in ("postprocess", "evaluate"):
        rc = 0
        for run in _runs_for_stage(args, cfg):
            if args.command == "postprocess":
                print(f"{run.meta['exp_id']}: processed -> {runner.run_postprocess(ctx, run)}")
                continue
            try:
                summary = runner.run_evaluate(ctx, run)
            except runner.IncompleteRunError as exc:
                ctx.logger.error(str(exc), extra={"event": "incomplete", "run": str(run.path)})
                rc = 2
                continue
            block = summary["results"][summary["split"]]
            _print_outcome({"exp_id": run.meta["exp_id"], "status": run.meta.get("status"), "run_dir": str(run.path),
                            **{k: block.get(k) for k in ("num_sheets", "macro_crr", "macro_wrr", "corpus_crr",
                                                         "corpus_wrr", "json_validity_rate")}})
        return rc
    if args.command in ("infer", "run"):
        jobs = _jobs_from_args(args, cfg)
        for job in jobs:
            job["evaluate"] = args.command == "run"
        outcomes = runner.run_sequence(ctx, jobs, strategy=args.gpu_strategy)
    elif args.command == "run-queue":
        if not cfg.experiments.queue:
            raise ValueError("experiments.queue is empty")
        jobs = runner.queue_jobs(cfg, cfg.experiments.queue, expand_experiments)
        record = run_store.timestamped_dir(cfg.output_root, "queue") / "queue.json"
        ctx.logger.info("queue start", extra={"event": "queue_start", "jobs": len(jobs), "record": str(record)})
        outcomes = runner.run_sequence(ctx, jobs, strategy=args.gpu_strategy, record_path=record,
                                       stop_on_failure=args.stop_on_failure)
    else:
        raise ValueError(f"unknown command {args.command}")
    for o in outcomes:
        _print_outcome(o)
    if any(o["status"] == "incomplete" for o in outcomes):
        return 2
    return 0 if all(o["status"] == "completed" and not o.get("error") for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
