#!/usr/bin/env python3
"""8-GPU inference for Qwen-Image-Edit-2511 on TextSculpt-Bench."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Any, Iterable

import torch
from PIL import Image
from tqdm import tqdm


EDIT_TYPES = ("add", "remove", "replace", "hybrid")


@dataclass(frozen=True)
class InferenceTask:
    index: int
    edit_type: str
    image_filename: str
    image_paths: tuple[str, ...]
    prompt: str
    output_path: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Qwen/Qwen-Image-Edit-2511 inference in parallel and save images "
            "with the TextSculpt-Bench output layout."
        )
    )
    parser.add_argument(
        "--instruction-dir",
        default="benchmark/instructions",
        help="Directory containing add/remove/replace/hybrid JSONL files.",
    )
    parser.add_argument(
        "--output-root",
        default="benchmark/generated",
        help="Root directory for generated images.",
    )
    parser.add_argument(
        "--model-name",
        default="qwen_image_edit_2511",
        help="Name used in benchmark/generated/<model_name>/...",
    )
    parser.add_argument(
        "--pretrained-model",
        default="Qwen/Qwen-Image-Edit-2511",
        help="Hugging Face model id or local checkpoint path.",
    )
    parser.add_argument(
        "--edit-types",
        nargs="+",
        choices=EDIT_TYPES,
        default=list(EDIT_TYPES),
        help="Edit types to run.",
    )
    parser.add_argument(
        "--image-field",
        action="append",
        default=None,
        help=(
            "JSONL field containing an input image path. Repeat this option for "
            "multi-image inputs. Defaults to image_path."
        ),
    )
    parser.add_argument(
        "--prompt-field",
        default="instruction",
        help="JSONL field containing the editing prompt.",
    )
    parser.add_argument(
        "--filename-field",
        default="image_filename",
        help="JSONL field containing the output filename.",
    )
    parser.add_argument("--num-gpus", type=int, default=8, help="Number of GPUs/processes to use.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument("--true-cfg-scale", type=float, default=4.0)
    parser.add_argument("--negative-prompt", default=" ")
    parser.add_argument("--num-inference-steps", type=int, default=40)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--num-images-per-prompt", type=int, default=1)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Torch dtype used when loading the pipeline.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on total samples, useful for smoke tests.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate images even when the target file already exists.",
    )
    parser.add_argument(
        "--disable-progress",
        action="store_true",
        help="Disable diffusers progress bars inside each worker.",
    )
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def iter_jsonl(path: str) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                loaded = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[Skip] Invalid JSON in {path}:{line_number}: {exc}")
                continue
            if not isinstance(loaded, dict):
                print(f"[Skip] Non-object JSON in {path}:{line_number}")
                continue
            yield loaded


def resolve_image_path(raw_path: str, instruction_path: str) -> str:
    if os.path.isabs(raw_path):
        return raw_path

    candidates = [
        os.path.abspath(os.path.join(os.getcwd(), raw_path)),
        os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(instruction_path)), raw_path)),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]


def collect_image_paths(entry: dict[str, Any], image_fields: list[str], instruction_path: str) -> tuple[str, ...]:
    image_paths: list[str] = []

    for field in image_fields:
        value = entry.get(field)
        if isinstance(value, str) and value:
            image_paths.append(resolve_image_path(value, instruction_path))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item:
                    image_paths.append(resolve_image_path(item, instruction_path))

    return tuple(image_paths)


def load_tasks(args: argparse.Namespace) -> list[InferenceTask]:
    image_fields = args.image_field or ["image_path"]
    tasks: list[InferenceTask] = []

    for edit_type in args.edit_types:
        instruction_path = os.path.join(args.instruction_dir, f"{edit_type}.jsonl")
        if not os.path.exists(instruction_path):
            print(f"[Skip] Instruction file not found: {instruction_path}")
            continue

        output_dir = os.path.join(args.output_root, args.model_name, edit_type)
        os.makedirs(output_dir, exist_ok=True)

        for entry in iter_jsonl(instruction_path):
            filename = entry.get(args.filename_field)
            prompt = entry.get(args.prompt_field)
            if not isinstance(filename, str) or not filename:
                print(f"[Skip] Missing filename field '{args.filename_field}' in {instruction_path}")
                continue
            if not isinstance(prompt, str) or not prompt.strip():
                print(f"[Skip] Missing prompt field '{args.prompt_field}' for {filename}")
                continue

            image_paths = collect_image_paths(entry, image_fields, instruction_path)
            if not image_paths:
                print(f"[Skip] Missing image field(s) {image_fields} for {filename}")
                continue

            missing_paths = [path for path in image_paths if not os.path.exists(path)]
            if missing_paths:
                print(f"[Skip] Input image not found for {filename}: {missing_paths[0]}")
                continue

            output_path = os.path.join(output_dir, filename)
            if os.path.exists(output_path) and not args.overwrite:
                continue

            tasks.append(
                InferenceTask(
                    index=len(tasks),
                    edit_type=edit_type,
                    image_filename=filename,
                    image_paths=image_paths,
                    prompt=prompt.strip(),
                    output_path=output_path,
                )
            )

            if args.max_samples is not None and len(tasks) >= args.max_samples:
                return tasks

    return tasks


def split_tasks(tasks: list[InferenceTask], num_parts: int) -> list[list[InferenceTask]]:
    buckets: list[list[InferenceTask]] = [[] for _ in range(num_parts)]
    for offset, task in enumerate(tasks):
        buckets[offset % num_parts].append(task)
    return buckets


def load_images(paths: tuple[str, ...]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def worker_main(gpu_id: int, tasks: list[InferenceTask], args: argparse.Namespace) -> int:
    if not tasks:
        return 0

    from diffusers import QwenImageEditPlusPipeline

    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        args.pretrained_model,
        torch_dtype=dtype_from_name(args.dtype),
    )
    print(f"[GPU {gpu_id}] pipeline loaded, tasks={len(tasks)}", flush=True)

    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=args.disable_progress)

    success_count = 0
    iterator = tqdm(tasks, desc=f"GPU {gpu_id}", position=gpu_id, leave=True)

    for task in iterator:
        try:
            os.makedirs(os.path.dirname(task.output_path), exist_ok=True)
            images = load_images(task.image_paths)
            generator = torch.Generator(device=device).manual_seed(args.seed + task.index)

            inputs = {
                "image": images,
                "prompt": task.prompt,
                "generator": generator,
                "true_cfg_scale": args.true_cfg_scale,
                "negative_prompt": args.negative_prompt,
                "num_inference_steps": args.num_inference_steps,
                "guidance_scale": args.guidance_scale,
                "num_images_per_prompt": args.num_images_per_prompt,
            }

            with torch.inference_mode():
                output = pipeline(**inputs)
                output_image = output.images[0]
                output_image.save(task.output_path)

            success_count += 1
        except Exception as exc:
            print(
                f"[GPU {gpu_id}] Failed {task.edit_type}/{task.image_filename}: {exc}",
                flush=True,
            )

    return success_count


def main() -> None:
    args = parse_args()

    if args.num_gpus < 1:
        print("Error: --num-gpus must be >= 1")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("Error: CUDA is not available")
        sys.exit(1)

    available_gpus = torch.cuda.device_count()
    if args.num_gpus > available_gpus:
        print(f"Error: requested {args.num_gpus} GPUs, but only {available_gpus} are visible")
        sys.exit(1)

    tasks = load_tasks(args)
    print(f"Tasks to process: {len(tasks)}")
    if not tasks:
        print("Nothing to do. Existing outputs are kept unless --overwrite is set.")
        return

    task_buckets = split_tasks(tasks, args.num_gpus)
    context = get_context("spawn")
    with context.Pool(processes=args.num_gpus) as pool:
        async_results = [
            pool.apply_async(worker_main, (gpu_id, task_buckets[gpu_id], args))
            for gpu_id in range(args.num_gpus)
        ]
        pool.close()
        pool.join()

    success_count = sum(result.get() for result in async_results)
    print(f"Inference complete: {success_count}/{len(tasks)} images saved")
    print(f"Output root: {os.path.abspath(os.path.join(args.output_root, args.model_name))}")


if __name__ == "__main__":
    main()
