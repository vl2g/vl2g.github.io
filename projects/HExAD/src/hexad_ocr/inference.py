"""Universal-prompt inference: one request per answer sheet (Side-A + Side-B images).

The user turn is identical for every model and for zero-shot and fine-tuned
inference::

    [<side label A>, <image A>, <side label B>, <image B>, <universal prompt>]

Only the chat template (special tokens, the default system turn of Qwen2/2.5)
and the vision patch grid differ between architectures. Decoding is greedy
with an explicit ``GenerationConfig`` so model-shipped defaults (sampling,
repetition penalty) never leak in.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from hexad_ocr.utils.gpu_utils import peak_memory, reset_peak_memory


class PromptError(ValueError):
    pass


@dataclass(frozen=True)
class Prompt:
    text: str
    version: str
    sha256: str            # of the prompt file bytes
    template_sha256: str   # of prompt + side labels + system message (what the model actually sees)
    is_placeholder: bool


def load_prompt(project_root: Path, prompt_cfg, sides, allow_placeholder: bool = False) -> Prompt:
    path = Path(prompt_cfg.path)
    path = path if path.is_absolute() else project_root / path
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if prompt_cfg.expected_sha256 is not None and sha != prompt_cfg.expected_sha256:
        raise PromptError(f"Prompt {path} has SHA-256 {sha}, config expects {prompt_cfg.expected_sha256}. "
                          "The universal prompt is frozen; update expected_sha256 only for a new prompt version.")
    text = raw.decode("utf-8").strip()
    if not text:
        raise PromptError(f"Prompt file {path} is empty")
    placeholder = prompt_cfg.placeholder_marker in text
    if placeholder and not allow_placeholder:
        raise PromptError(f"Prompt {path} still contains the placeholder marker {prompt_cfg.placeholder_marker!r}. "
                          "Finalize it, or pass --allow-placeholder-prompt for smoke tests only.")
    template = {"prompt": text, "side_labels": [prompt_cfg.side_labels[s] for s in sides],
                "system_message": prompt_cfg.system_message}
    import json

    template_sha = hashlib.sha256(json.dumps(template, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return Prompt(text, prompt_cfg.version, sha, template_sha, placeholder)


def build_messages(prompt: Prompt, sides, side_labels: dict, system_message: Optional[str]) -> list:
    content = []
    for side in sides:
        content.append({"type": "text", "text": side_labels[side]})
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt.text})
    messages = [{"role": "user", "content": content}]
    if system_message is not None:
        messages.insert(0, {"role": "system", "content": [{"type": "text", "text": system_message}]})
    return messages


def build_generation_config(model, gen_cfg):
    """Greedy decoding from a fresh config: only EOS/PAD ids are taken from the model."""
    from transformers import GenerationConfig

    shipped = model.generation_config
    return GenerationConfig(
        max_new_tokens=gen_cfg.max_new_tokens,
        do_sample=gen_cfg.do_sample,
        num_beams=gen_cfg.num_beams,
        repetition_penalty=gen_cfg.repetition_penalty,
        eos_token_id=shipped.eos_token_id,
        pad_token_id=shipped.pad_token_id,
        bos_token_id=shipped.bos_token_id,
    )


@dataclass
class GenerationOutput:
    text: str
    prompt_tokens: int
    generated_tokens: int
    hit_max_new_tokens: bool
    seconds: float
    image_grid_thw: list
    model_pixels: list
    peak_memory: dict = field(default_factory=dict)
    batch_size: int = 1               # sheets in the forward pass; ``seconds`` is the per-sheet share of the batch


class QwenVLEngine:
    """Holds the loaded model/processor; ``generate`` runs one answer sheet."""

    def __init__(self, loaded, prompt: Prompt, base_cfg):
        self.loaded = loaded
        self.prompt = prompt
        self.sides = list(base_cfg.data.sides)
        self.max_pixels = base_cfg.image_input.max_pixels
        self.messages = build_messages(prompt, self.sides, base_cfg.prompt.side_labels, base_cfg.prompt.system_message)
        self.chat_text = loaded.processor.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        self.generation_config = build_generation_config(loaded.model, base_cfg.generation)
        self.eos_ids = set(_as_list(self.generation_config.eos_token_id))
        # Batches (inference.batch_size > 1) are left-padded so every row's generation starts at the same position.
        loaded.processor.tokenizer.padding_side = "left"

    def describe(self) -> dict:
        return {
            "chat_text": self.chat_text,
            "chat_text_sha256": hashlib.sha256(self.chat_text.encode("utf-8")).hexdigest(),
            "generation_config": self.generation_config.to_diff_dict(),
            "use_model_defaults": False,
        }

    def prepare_inputs(self, images: list):
        proc = self.loaded.processor
        inputs = proc(text=[self.chat_text], images=images, return_tensors="pt")
        patch = proc.image_processor.patch_size
        grids = inputs["image_grid_thw"].tolist()
        pixels = [int(h) * patch * int(w) * patch for _, h, w in grids]
        if len(grids) != len(images) or any(p > self.max_pixels for p in pixels):
            raise RuntimeError(f"Processor ignored the pixel budget: grids={grids} pixels={pixels} max={self.max_pixels}")
        return inputs, grids, pixels

    def generate(self, images: list, max_new_tokens: Optional[int] = None) -> GenerationOutput:
        import torch

        reset_peak_memory()
        torch.cuda.synchronize()
        start = time.perf_counter()
        inputs, grids, pixels = self.prepare_inputs(images)
        inputs = inputs.to(self.loaded.input_device)
        gen_config = self.generation_config
        if max_new_tokens is not None:
            import copy

            gen_config = copy.deepcopy(gen_config)
            gen_config.max_new_tokens = max_new_tokens
        with torch.inference_mode():
            # use_model_defaults=False: transformers >= 4.50 otherwise replaces every value equal to the library
            # default (e.g. do_sample=False) by the model's shipped generation_config (Qwen3-VL samples by default).
            out = self.loaded.model.generate(**inputs, generation_config=gen_config, use_model_defaults=False)
        torch.cuda.synchronize()
        n_prompt = int(inputs["input_ids"].shape[1])
        new_tokens = out[0, n_prompt:].tolist()
        text = self.loaded.processor.decode(new_tokens, skip_special_tokens=True)
        seconds = time.perf_counter() - start
        ended_with_eos = bool(new_tokens) and new_tokens[-1] in self.eos_ids
        return GenerationOutput(
            text=text,
            prompt_tokens=n_prompt,
            generated_tokens=len(new_tokens),
            hit_max_new_tokens=(not ended_with_eos) and len(new_tokens) >= gen_config.max_new_tokens,
            seconds=seconds,
            image_grid_thw=grids,
            model_pixels=pixels,
            peak_memory=peak_memory(),
        )


    def generate_batch(self, images_per_sheet: list) -> list:
        """Several answer sheets in one forward pass (left padding). Same prompt and decoding as ``generate``.

        FP16 numerics of a padded batch can differ from batch size 1, so the batch size is part of the inference
        fingerprint and must be identical across compared experiments. ``seconds`` = batch time / batch size."""
        import torch

        n = len(images_per_sheet)
        if n == 1:
            return [self.generate(images_per_sheet[0])]
        proc = self.loaded.processor
        reset_peak_memory()
        torch.cuda.synchronize()
        start = time.perf_counter()
        flat = [img for images in images_per_sheet for img in images]
        inputs = proc(text=[self.chat_text] * n, images=flat, padding=True, return_tensors="pt")
        patch = proc.image_processor.patch_size
        grids = inputs["image_grid_thw"].tolist()
        pixels = [int(h) * patch * int(w) * patch for _, h, w in grids]
        if len(grids) != len(flat) or any(p > self.max_pixels for p in pixels):
            raise RuntimeError(f"Processor ignored the pixel budget: grids={grids} pixels={pixels} max={self.max_pixels}")
        prompt_lengths = inputs["attention_mask"].sum(dim=1).tolist()
        inputs = inputs.to(self.loaded.input_device)
        with torch.inference_mode():
            out = self.loaded.model.generate(**inputs, generation_config=self.generation_config, use_model_defaults=False)
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - start) / n
        memory = peak_memory()
        n_prompt = int(inputs["input_ids"].shape[1])
        results, k = [], 0
        for row in range(n):
            tokens = out[row, n_prompt:].tolist()
            end = next((i for i, t in enumerate(tokens) if t in self.eos_ids), None)
            generated = tokens if end is None else tokens[:end + 1]
            per_sheet = len(images_per_sheet[row])
            results.append(GenerationOutput(
                text=proc.decode(generated, skip_special_tokens=True),
                prompt_tokens=int(prompt_lengths[row]),
                generated_tokens=len(generated),
                hit_max_new_tokens=end is None and len(tokens) >= self.generation_config.max_new_tokens,
                seconds=seconds,
                image_grid_thw=grids[k:k + per_sheet],
                model_pixels=pixels[k:k + per_sheet],
                peak_memory=memory,
                batch_size=n,
            ))
            k += per_sheet
        return results


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]
