#!/usr/bin/env python3
"""Summarize full and subset evaluation results across models and edit types."""

import argparse
import json
import os
import shutil
import sys
from typing import Any
from typing import Optional

from core import ensure_dir, load_jsonl_lines


EDIT_TYPE_ORDER = ["add", "remove", "replace", "hybrid"]
DEFAULT_SUBSET_SELECTION_MODELS = ["nanopro", "seedream4p5", "seedream4p0", "qwen", "firered1p0"]
SOURCE_DIRS = {
    "pexels_real": "images/pexels_real",
    "nano_poster": "images/nano_poster",
}


def as_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def as_float_default(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return default


def load_json_file(file_path: str) -> Optional[dict[str, Any]]:
    if not os.path.exists(file_path):
        return None
    try:
        with open(file_path, "r", encoding="utf-8") as infile:
            data = json.load(infile)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def count_existing_records(details_path: str, total_samples: Optional[int]) -> Optional[int]:
    if os.path.exists(details_path):
        return len(load_jsonl_lines(details_path))
    return total_samples


def load_instruction_counts(instruction_dir: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for edit_type in EDIT_TYPE_ORDER:
        path = os.path.join(instruction_dir, f"step2_{edit_type}.jsonl")
        if not os.path.exists(path):
            raise ValueError(f"Missing instruction file for {edit_type}: {path}")
        counts[edit_type] = len(load_jsonl_lines(path))
    return counts


def load_instruction_records(instruction_dir: str, edit_type: str) -> list[dict[str, Any]]:
    path = os.path.join(instruction_dir, f"step2_{edit_type}.jsonl")
    if not os.path.exists(path):
        raise ValueError(f"Missing instruction file for {edit_type}: {path}")
    records = load_jsonl_lines(path)
    return [record for record in records if isinstance(record, dict)]


def discover_models(eval_root: str) -> list[str]:
    models: list[str] = []
    for name in sorted(os.listdir(eval_root)):
        full_path = os.path.join(eval_root, name)
        if os.path.isdir(full_path):
            models.append(name)
    return models


def normalize_model_names(values: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        for part in value.split(","):
            name = part.strip()
            if not name or name in seen:
                continue
            normalized.append(name)
            seen.add(name)
    return normalized


def compute_overall(text_accuracy: float, visual_quality: float, bg_preservation: float) -> float:
    return (text_accuracy + visual_quality + bg_preservation) / 3.0


def compute_record_overall(vqa_record: dict[str, Any], bg_record: Optional[dict[str, Any]]) -> float:
    text_score = as_float_default(vqa_record.get("text_accuracy_score"), 0.0)
    visual_score = as_float_default(vqa_record.get("visual_quality_score"), 0.0)
    bg_score = as_float_default(bg_record.get("ssim"), 0.0) if bg_record is not None else 0.0
    return (text_score + visual_score + bg_score) / 3.0


def normalize_path_for_report(path: str) -> str:
    normalized = os.path.normpath(path).replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def infer_image_source(image_path: Any) -> str:
    if not isinstance(image_path, str) or not image_path:
        return "other"

    normalized = normalize_path_for_report(image_path)
    for source_name, source_dir in SOURCE_DIRS.items():
        normalized_source_dir = normalize_path_for_report(source_dir)
        if (
            normalized == normalized_source_dir
            or normalized.startswith(f"{normalized_source_dir}/")
            or f"/{normalized_source_dir}/" in normalized
        ):
            return source_name
    return "other"


def image_identity(record: dict[str, Any]) -> str:
    image_path = record.get("image_path")
    if isinstance(image_path, str) and image_path:
        return normalize_path_for_report(image_path)

    filename = record.get("filename")
    if isinstance(filename, str) and filename:
        return filename
    return ""


def load_bg_average(run_dir: str, bg_json: Optional[dict[str, Any]]) -> Optional[float]:
    bg_preservation = as_float(bg_json.get("average_bg_consistency_score") if bg_json else None)
    if bg_preservation is not None:
        return bg_preservation

    details_path = os.path.join(run_dir, "bg_score_v2_details.jsonl")
    if not os.path.exists(details_path):
        return None

    bg_records = load_jsonl_lines(details_path)
    ssim_values = [as_float(record.get("ssim")) for record in bg_records if isinstance(record, dict)]
    valid_ssim_values = [value for value in ssim_values if value is not None]
    if not valid_ssim_values:
        return None
    return sum(valid_ssim_values) / len(valid_ssim_values)


def load_edit_type_summary(run_dir: str, expected_count: int) -> dict[str, Any]:
    vqa_json = load_json_file(os.path.join(run_dir, "vqa_v2.json"))
    bg_json = load_json_file(os.path.join(run_dir, "bg_score_v2.json"))

    vqa_total_samples = None
    if vqa_json and isinstance(vqa_json.get("total_samples"), int):
        vqa_total_samples = int(vqa_json["total_samples"])

    bg_total_samples = None
    if bg_json and isinstance(bg_json.get("total_samples"), int):
        bg_total_samples = int(bg_json["total_samples"])

    vqa_count = count_existing_records(os.path.join(run_dir, "vqa_v2_details.jsonl"), vqa_total_samples)
    bg_count = count_existing_records(os.path.join(run_dir, "bg_score_v2_details.jsonl"), bg_total_samples)

    vqa_complete = vqa_count == expected_count
    bg_complete = bg_count == expected_count
    complete = vqa_complete and bg_complete

    if not complete:
        return {
            "expected_count": expected_count,
            "vqa_count": vqa_count,
            "bg_count": bg_count,
            "vqa_complete": vqa_complete,
            "bg_complete": bg_complete,
            "complete": False,
            "text_accuracy": None,
            "visual_quality": None,
            "bg_preservation": None,
            "overall": None,
        }

    text_accuracy = as_float(vqa_json.get("average_text_accuracy_score") if vqa_json else None)
    visual_quality = as_float(vqa_json.get("average_visual_quality_score") if vqa_json else None)
    bg_preservation = load_bg_average(run_dir, bg_json)

    if text_accuracy is None or visual_quality is None or bg_preservation is None:
        return {
            "expected_count": expected_count,
            "vqa_count": vqa_count,
            "bg_count": bg_count,
            "vqa_complete": vqa_complete,
            "bg_complete": bg_complete,
            "complete": False,
            "text_accuracy": None,
            "visual_quality": None,
            "bg_preservation": None,
            "overall": None,
        }

    return {
        "expected_count": expected_count,
        "vqa_count": vqa_count,
        "bg_count": bg_count,
        "vqa_complete": vqa_complete,
        "bg_complete": bg_complete,
        "complete": True,
        "text_accuracy": text_accuracy,
        "visual_quality": visual_quality,
        "bg_preservation": bg_preservation,
        "overall": compute_overall(text_accuracy, visual_quality, bg_preservation),
    }


def average_metric(values: list[Optional[float]]) -> Optional[float]:
    valid_values = [value for value in values if value is not None]
    if not valid_values:
        return None
    return sum(valid_values) / len(valid_values)


def weighted_average_metric(values_with_weights: list[tuple[Optional[float], int]]) -> Optional[float]:
    weighted_sum = 0.0
    total_weight = 0
    for value, weight in values_with_weights:
        if value is None or weight <= 0:
            continue
        weighted_sum += value * weight
        total_weight += weight
    if total_weight == 0:
        return None
    return weighted_sum / total_weight


def build_model_summary(model: str, eval_root: str, instruction_counts: dict[str, int]) -> dict[str, Any]:
    per_type: dict[str, dict[str, Any]] = {}
    for edit_type in EDIT_TYPE_ORDER:
        run_dir = os.path.join(eval_root, model, edit_type)
        per_type[edit_type] = load_edit_type_summary(run_dir, instruction_counts[edit_type])

    overall_text_accuracy = weighted_average_metric(
        [(per_type[edit_type]["text_accuracy"], instruction_counts[edit_type]) for edit_type in EDIT_TYPE_ORDER]
    )
    overall_visual_quality = weighted_average_metric(
        [(per_type[edit_type]["visual_quality"], instruction_counts[edit_type]) for edit_type in EDIT_TYPE_ORDER]
    )
    overall_bg_preservation = weighted_average_metric(
        [(per_type[edit_type]["bg_preservation"], instruction_counts[edit_type]) for edit_type in EDIT_TYPE_ORDER]
    )
    overall_overall = None
    if (
        overall_text_accuracy is not None
        and overall_visual_quality is not None
        and overall_bg_preservation is not None
    ):
        overall_overall = (
            overall_text_accuracy + overall_visual_quality + overall_bg_preservation
        ) / 3.0

    overall = {
        "text_accuracy": overall_text_accuracy,
        "visual_quality": overall_visual_quality,
        "bg_preservation": overall_bg_preservation,
        "overall": overall_overall,
    }
    return {"model": model, "per_type": per_type, "overall": overall}


def load_evaluation_index(eval_root: str, model: str, edit_type: str) -> dict[str, dict[str, float]]:
    run_dir = os.path.join(eval_root, model, edit_type)
    vqa_path = os.path.join(run_dir, "vqa_v2_details.jsonl")
    bg_path = os.path.join(run_dir, "bg_score_v2_details.jsonl")

    if not os.path.exists(vqa_path):
        return {}

    vqa_records = load_jsonl_lines(vqa_path)
    bg_records = load_jsonl_lines(bg_path) if os.path.exists(bg_path) else []

    vqa_by_filename: dict[str, dict[str, Any]] = {}
    for record in vqa_records:
        if not isinstance(record, dict):
            continue
        filename = record.get("filename")
        if isinstance(filename, str) and filename:
            vqa_by_filename[filename] = record

    bg_by_filename: dict[str, dict[str, Any]] = {}
    for record in bg_records:
        if not isinstance(record, dict):
            continue
        filename = record.get("filename")
        if isinstance(filename, str) and filename:
            bg_by_filename[filename] = record

    indexed: dict[str, dict[str, float]] = {}
    for filename, vqa_record in vqa_by_filename.items():
        bg_record = bg_by_filename.get(filename)
        text_accuracy = as_float(vqa_record.get("text_accuracy_score"))
        visual_quality = as_float(vqa_record.get("visual_quality_score"))
        if text_accuracy is None or visual_quality is None:
            continue
        bg_preservation = as_float(bg_record.get("ssim")) if isinstance(bg_record, dict) else None
        if bg_preservation is None:
            bg_preservation = 0.0

        indexed[filename] = {
            "text_accuracy": text_accuracy,
            "visual_quality": visual_quality,
            "bg_preservation": bg_preservation,
            "overall": compute_record_overall(vqa_record, bg_record),
        }
    return indexed


def select_subset_for_type(
    instruction_records: list[dict[str, Any]],
    model_indices: dict[str, dict[str, dict[str, float]]],
    quota: int,
    mean_weight: float,
    gap_weight: float,
    easy_mean_threshold: float,
    easy_gap_threshold: float,
) -> tuple[set[str], dict[str, int], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    stats = {
        "total_instructions": len(instruction_records),
        "missing_eval": 0,
        "filtered_easy": 0,
        "available": 0,
        "selected": 0,
        "quota": quota,
    }

    for record in instruction_records:
        filename = record.get("image_filename")
        if not isinstance(filename, str) or not filename:
            continue

        per_model_scores: list[float] = []
        missing = False
        for model_name in model_indices:
            model_metric = model_indices[model_name].get(filename)
            if model_metric is None:
                missing = True
                break
            score = as_float(model_metric.get("overall"))
            if score is None:
                missing = True
                break
            per_model_scores.append(score)

        if missing or not per_model_scores:
            stats["missing_eval"] += 1
            continue

        mean_score = sum(per_model_scores) / len(per_model_scores)
        gap_score = max(per_model_scores) - min(per_model_scores)
        if mean_score > easy_mean_threshold and gap_score < easy_gap_threshold:
            stats["filtered_easy"] += 1
            continue

        select_score = mean_weight * (1.0 - mean_score) + gap_weight * gap_score
        candidates.append(
            {
                "filename": filename,
                "image_path": record.get("image_path"),
                "image_source": infer_image_source(record.get("image_path")),
                "mean_score": mean_score,
                "gap_score": gap_score,
                "select_score": select_score,
            }
        )

    stats["available"] = len(candidates)
    if quota <= 0:
        return set(), stats, []

    candidates.sort(
        key=lambda item: (
            as_float_default(item.get("select_score"), 0.0),
            -as_float_default(item.get("mean_score"), 0.0),
            as_float_default(item.get("gap_score"), 0.0),
        ),
        reverse=True,
    )
    selected = candidates[:quota]
    selected_filenames: set[str] = set()
    for item in selected:
        filename = item.get("filename")
        if isinstance(filename, str) and filename:
            selected_filenames.add(filename)
    stats["selected"] = len(selected_filenames)
    return selected_filenames, stats, selected


def compute_subset_model_summary(
    model: str,
    model_indices_by_type: dict[str, dict[str, dict[str, float]]],
    selected_by_type: dict[str, set[str]],
) -> dict[str, Any]:
    per_type: dict[str, dict[str, Any]] = {}
    for edit_type in EDIT_TYPE_ORDER:
        selected_filenames = selected_by_type.get(edit_type, set())
        metrics_by_filename = model_indices_by_type.get(edit_type, {})

        if not selected_filenames:
            per_type[edit_type] = {
                "selected_count": 0,
                "text_accuracy": None,
                "visual_quality": None,
                "bg_preservation": None,
                "overall": None,
            }
            continue

        text_scores: list[Optional[float]] = []
        visual_scores: list[Optional[float]] = []
        bg_scores: list[Optional[float]] = []
        overall_scores: list[Optional[float]] = []

        for filename in selected_filenames:
            metrics = metrics_by_filename.get(filename)
            if not isinstance(metrics, dict):
                continue
            text_scores.append(as_float(metrics.get("text_accuracy")))
            visual_scores.append(as_float(metrics.get("visual_quality")))
            bg_scores.append(as_float(metrics.get("bg_preservation")))
            overall_scores.append(as_float(metrics.get("overall")))

        per_type[edit_type] = {
            "selected_count": len([value for value in overall_scores if value is not None]),
            "text_accuracy": average_metric(text_scores),
            "visual_quality": average_metric(visual_scores),
            "bg_preservation": average_metric(bg_scores),
            "overall": average_metric(overall_scores),
        }

    overall_text_accuracy = weighted_average_metric(
        [(per_type[edit_type]["text_accuracy"], per_type[edit_type]["selected_count"]) for edit_type in EDIT_TYPE_ORDER]
    )
    overall_visual_quality = weighted_average_metric(
        [(per_type[edit_type]["visual_quality"], per_type[edit_type]["selected_count"]) for edit_type in EDIT_TYPE_ORDER]
    )
    overall_bg_preservation = weighted_average_metric(
        [(per_type[edit_type]["bg_preservation"], per_type[edit_type]["selected_count"]) for edit_type in EDIT_TYPE_ORDER]
    )
    overall_overall = weighted_average_metric(
        [(per_type[edit_type]["overall"], per_type[edit_type]["selected_count"]) for edit_type in EDIT_TYPE_ORDER]
    )

    overall = {
        "text_accuracy": overall_text_accuracy,
        "visual_quality": overall_visual_quality,
        "bg_preservation": overall_bg_preservation,
        "overall": overall_overall,
    }
    return {"model": model, "per_type": per_type, "overall": overall}


def format_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return str(value)


def make_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def format_row(row: list[str]) -> str:
        return " | ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row))

    separator = "-+-".join("-" * width for width in widths)
    lines = [format_row(headers), separator]
    lines.extend(format_row(row) for row in rows)
    return "\n".join(lines)


def build_completeness_rows(model_summaries: list[dict[str, Any]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for summary in model_summaries:
        model = summary["model"]
        for edit_type in EDIT_TYPE_ORDER:
            info = summary["per_type"][edit_type]
            rows.append(
                [
                    model,
                    edit_type,
                    format_value(info["expected_count"]),
                    format_value(info["vqa_count"]),
                    format_value(info["bg_count"]),
                    format_value(info["vqa_complete"]),
                    format_value(info["bg_complete"]),
                    format_value(info["complete"]),
                ]
            )
    return rows


def build_summary_rows(model_summaries: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    headers = ["Model"]
    for edit_type in EDIT_TYPE_ORDER + ["overall"]:
        prefix = edit_type.capitalize()
        headers.extend(
            [
                f"{prefix} TA",
                f"{prefix} VQ",
                f"{prefix} BG",
                f"{prefix} Overall",
            ]
        )

    rows: list[list[str]] = []
    for summary in model_summaries:
        row = [summary["model"]]
        for edit_type in EDIT_TYPE_ORDER:
            info = summary["per_type"][edit_type]
            row.extend(
                [
                    format_value(info["text_accuracy"]),
                    format_value(info["visual_quality"]),
                    format_value(info["bg_preservation"]),
                    format_value(info["overall"]),
                ]
            )

        overall = summary["overall"]
        row.extend(
            [
                format_value(overall["text_accuracy"]),
                format_value(overall["visual_quality"]),
                format_value(overall["bg_preservation"]),
                format_value(overall["overall"]),
            ]
        )
        rows.append(row)

    return headers, rows


def build_subset_selection_rows(selection_stats: dict[str, dict[str, int]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for edit_type in EDIT_TYPE_ORDER:
        stats = selection_stats[edit_type]
        rows.append(
            [
                edit_type,
                format_value(stats["total_instructions"]),
                format_value(stats["missing_eval"]),
                format_value(stats["filtered_easy"]),
                format_value(stats["available"]),
                format_value(stats["selected"]),
                format_value(stats["quota"]),
            ]
        )
    return rows


def build_subset_summary_rows(model_summaries: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    headers = ["Model"]
    for edit_type in EDIT_TYPE_ORDER + ["overall"]:
        prefix = edit_type.capitalize()
        headers.extend(
            [
                f"{prefix} N",
                f"{prefix} TA",
                f"{prefix} VQ",
                f"{prefix} BG",
                f"{prefix} Overall",
            ]
        )

    rows: list[list[str]] = []
    for summary in model_summaries:
        row = [summary["model"]]
        for edit_type in EDIT_TYPE_ORDER:
            info = summary["per_type"][edit_type]
            row.extend(
                [
                    format_value(info["selected_count"]),
                    format_value(info["text_accuracy"]),
                    format_value(info["visual_quality"]),
                    format_value(info["bg_preservation"]),
                    format_value(info["overall"]),
                ]
            )

        overall = summary["overall"]
        overall_n = sum(summary["per_type"][edit_type]["selected_count"] for edit_type in EDIT_TYPE_ORDER)
        row.extend(
            [
                format_value(overall_n),
                format_value(overall["text_accuracy"]),
                format_value(overall["visual_quality"]),
                format_value(overall["bg_preservation"]),
                format_value(overall["overall"]),
            ]
        )
        rows.append(row)
    return headers, rows


def build_top_selected_rows(selected_items: list[dict[str, Any]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for rank, item in enumerate(selected_items, start=1):
        filename = item.get("filename")
        image_source = item.get("image_source")
        rows.append(
            [
                str(rank),
                filename if isinstance(filename, str) else "",
                image_source if isinstance(image_source, str) else "",
                format_value(item.get("select_score")),
                format_value(item.get("mean_score")),
                format_value(item.get("gap_score")),
            ]
        )
    return rows


def build_subset_source_stats(selected_items: list[dict[str, Any]]) -> dict[str, Any]:
    selected_count = len(selected_items)
    source_counts = {source_name: 0 for source_name in SOURCE_DIRS}
    other_count = 0

    for item in selected_items:
        image_source = item.get("image_source")
        if isinstance(image_source, str) and image_source in source_counts:
            source_counts[image_source] += 1
        else:
            other_count += 1

    def ratio(count: int) -> float:
        return count / selected_count if selected_count > 0 else 0.0

    return {
        "selected_count": selected_count,
        "pexels_real_count": source_counts["pexels_real"],
        "pexels_real_ratio": ratio(source_counts["pexels_real"]),
        "nano_poster_count": source_counts["nano_poster"],
        "nano_poster_ratio": ratio(source_counts["nano_poster"]),
        "other_count": other_count,
        "other_ratio": ratio(other_count),
    }


def build_subset_source_rows(subset_source_stats_by_type: dict[str, dict[str, Any]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for edit_type in EDIT_TYPE_ORDER:
        stats = subset_source_stats_by_type.get(edit_type, {})
        rows.append(
            [
                edit_type,
                format_value(stats.get("selected_count", 0)),
                format_value(stats.get("pexels_real_count", 0)),
                format_value(stats.get("pexels_real_ratio", 0.0)),
                format_value(stats.get("nano_poster_count", 0)),
                format_value(stats.get("nano_poster_ratio", 0.0)),
                format_value(stats.get("other_count", 0)),
                format_value(stats.get("other_ratio", 0.0)),
            ]
        )
    return rows


def build_unique_subset_source_stats(selected_items_by_type: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    source_to_images: dict[str, set[str]] = {source_name: set() for source_name in SOURCE_DIRS}
    source_to_images["other"] = set()

    for selected_items in selected_items_by_type.values():
        for item in selected_items:
            identity = image_identity(item)
            if not identity:
                continue
            image_source = item.get("image_source")
            if not isinstance(image_source, str) or image_source not in source_to_images:
                image_source = "other"
            source_to_images[image_source].add(identity)

    unique_total = sum(len(images) for images in source_to_images.values())

    def ratio(count: int) -> float:
        return count / unique_total if unique_total > 0 else 0.0

    return {
        "unique_total": unique_total,
        "pexels_real_count": len(source_to_images["pexels_real"]),
        "pexels_real_ratio": ratio(len(source_to_images["pexels_real"])),
        "nano_poster_count": len(source_to_images["nano_poster"]),
        "nano_poster_ratio": ratio(len(source_to_images["nano_poster"])),
        "other_count": len(source_to_images["other"]),
        "other_ratio": ratio(len(source_to_images["other"])),
    }


def build_unique_subset_source_rows(unique_source_stats: dict[str, Any]) -> list[list[str]]:
    return [
        [
            "deduped",
            format_value(unique_source_stats.get("unique_total", 0)),
            format_value(unique_source_stats.get("pexels_real_count", 0)),
            format_value(unique_source_stats.get("pexels_real_ratio", 0.0)),
            format_value(unique_source_stats.get("nano_poster_count", 0)),
            format_value(unique_source_stats.get("nano_poster_ratio", 0.0)),
            format_value(unique_source_stats.get("other_count", 0)),
            format_value(unique_source_stats.get("other_ratio", 0.0)),
        ]
    ]


def resolve_existing_path(path: str, workspace_root: str) -> str:
    if not path:
        return ""
    if os.path.isabs(path):
        return path if os.path.exists(path) else path
    candidates = [
        os.path.abspath(os.path.join(workspace_root, path)),
        os.path.abspath(path),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]


def load_instruction_index_by_type(instruction_dir: str) -> dict[str, dict[str, dict[str, Any]]]:
    instruction_index: dict[str, dict[str, dict[str, Any]]] = {}
    for edit_type in EDIT_TYPE_ORDER:
        instruction_index[edit_type] = {}
        for record in load_instruction_records(instruction_dir, edit_type):
            filename = record.get("image_filename")
            if isinstance(filename, str) and filename:
                instruction_index[edit_type][filename] = record
    return instruction_index


def compare_subset_models(
    selected_by_type: dict[str, set[str]],
    model_indices: dict[str, dict[str, dict[str, dict[str, float]]]],
    instruction_index: dict[str, dict[str, dict[str, Any]]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    base_model = args.compare_base_model
    target_model = args.compare_target_model
    if not base_model or not target_model:
        return []

    rows: list[dict[str, Any]] = []
    workspace_root = os.getcwd()
    for edit_type in EDIT_TYPE_ORDER:
        selected_filenames = selected_by_type.get(edit_type, set())
        if not selected_filenames:
            continue

        base_metrics_by_filename = model_indices.get(base_model, {}).get(edit_type, {})
        target_metrics_by_filename = model_indices.get(target_model, {}).get(edit_type, {})
        for filename in selected_filenames:
            base_metrics = base_metrics_by_filename.get(filename)
            target_metrics = target_metrics_by_filename.get(filename)
            if not isinstance(base_metrics, dict) or not isinstance(target_metrics, dict):
                continue

            base_overall = as_float(base_metrics.get("overall"))
            target_overall = as_float(target_metrics.get("overall"))
            if base_overall is None or target_overall is None:
                continue

            delta_overall = target_overall - base_overall
            if base_overall > args.compare_base_max_overall:
                continue
            if target_overall < args.compare_target_min_overall:
                continue
            if delta_overall < args.compare_min_delta_overall:
                continue

            instruction_record = instruction_index.get(edit_type, {}).get(filename, {})
            image_path = instruction_record.get("image_path") if isinstance(instruction_record, dict) else ""
            instruction = instruction_record.get("instruction") if isinstance(instruction_record, dict) else ""
            rows.append(
                {
                    "edit_type": edit_type,
                    "filename": filename,
                    "image_path": resolve_existing_path(str(image_path or ""), workspace_root),
                    "instruction": instruction if isinstance(instruction, str) else "",
                    "base_model": base_model,
                    "target_model": target_model,
                    "base_generated_path": resolve_existing_path(
                        os.path.join(args.generated_root, base_model, edit_type, filename),
                        workspace_root,
                    ),
                    "target_generated_path": resolve_existing_path(
                        os.path.join(args.generated_root, target_model, edit_type, filename),
                        workspace_root,
                    ),
                    "base_text_accuracy": base_metrics.get("text_accuracy"),
                    "base_visual_quality": base_metrics.get("visual_quality"),
                    "base_bg_preservation": base_metrics.get("bg_preservation"),
                    "base_overall": base_overall,
                    "target_text_accuracy": target_metrics.get("text_accuracy"),
                    "target_visual_quality": target_metrics.get("visual_quality"),
                    "target_bg_preservation": target_metrics.get("bg_preservation"),
                    "target_overall": target_overall,
                    "delta_text_accuracy": as_float_default(target_metrics.get("text_accuracy"), 0.0)
                    - as_float_default(base_metrics.get("text_accuracy"), 0.0),
                    "delta_visual_quality": as_float_default(target_metrics.get("visual_quality"), 0.0)
                    - as_float_default(base_metrics.get("visual_quality"), 0.0),
                    "delta_bg_preservation": as_float_default(target_metrics.get("bg_preservation"), 0.0)
                    - as_float_default(base_metrics.get("bg_preservation"), 0.0),
                    "delta_overall": delta_overall,
                }
            )

    rows.sort(
        key=lambda row: (
            as_float_default(row.get("delta_overall"), 0.0),
            as_float_default(row.get("target_overall"), 0.0),
            -as_float_default(row.get("base_overall"), 0.0),
        ),
        reverse=True,
    )
    if args.compare_top_k > 0:
        rows = rows[: args.compare_top_k]
    return rows


def write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)) or ".")
    with open(path, "w", encoding="utf-8") as outfile:
        for row in rows:
            outfile.write(json.dumps(row, ensure_ascii=False) + "\n")


def html_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def relpath_for_html(path: str, html_path: str) -> str:
    if not path:
        return ""
    try:
        return os.path.relpath(path, os.path.dirname(os.path.abspath(html_path)))
    except ValueError:
        return path


def render_image_cell(path: str, html_path: str, label: str) -> str:
    if not path or not os.path.exists(path):
        return f'<div class="missing">{html_escape(label)} missing<br>{html_escape(path)}</div>'
    src = html_escape(relpath_for_html(path, html_path))
    return f'<img src="{src}" alt="{html_escape(label)}">'


def write_compare_html(path: str, rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)) or ".")
    parts = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        "<title>Subset Pairwise Comparison</title>",
        "<style>",
        "body{font-family:Arial,sans-serif;margin:24px;background:#f6f7f9;color:#1f2933}",
        ".case{background:white;border:1px solid #d8dde6;border-radius:8px;margin:0 0 24px;padding:16px}",
        ".meta{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-bottom:12px;font-size:14px}",
        ".images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;align-items:start}",
        ".panel{min-width:0}.panel h3{font-size:14px;margin:0 0 8px}.panel img{width:100%;height:auto;border:1px solid #ccd3de;border-radius:6px;background:#fff}",
        ".instruction{white-space:pre-wrap;background:#f2f4f7;border-radius:6px;padding:10px;margin:12px 0}",
        ".missing{font-size:13px;color:#9a3412;background:#fff7ed;border:1px solid #fed7aa;border-radius:6px;padding:12px}",
        "</style>",
        "</head>",
        "<body>",
        "<h1>Subset Pairwise Comparison</h1>",
        (
            f"<p>Base: <b>{html_escape(args.compare_base_model)}</b>, "
            f"Target: <b>{html_escape(args.compare_target_model)}</b>, "
            f"shown: {len(rows)}</p>"
        ),
    ]
    for rank, row in enumerate(rows, start=1):
        parts.extend(
            [
                '<section class="case">',
                f"<h2>#{rank} {html_escape(row.get('edit_type'))} / {html_escape(row.get('filename'))}</h2>",
                '<div class="meta">',
                f"<div>base overall: <b>{format_value(row.get('base_overall'))}</b></div>",
                f"<div>target overall: <b>{format_value(row.get('target_overall'))}</b></div>",
                f"<div>delta overall: <b>{format_value(row.get('delta_overall'))}</b></div>",
                f"<div>delta TA/VQ/BG: {format_value(row.get('delta_text_accuracy'))} / {format_value(row.get('delta_visual_quality'))} / {format_value(row.get('delta_bg_preservation'))}</div>",
                "</div>",
                f'<div class="instruction">{html_escape(row.get("instruction"))}</div>',
                '<div class="images">',
                f'<div class="panel"><h3>Original</h3>{render_image_cell(str(row.get("image_path", "")), path, "original")}</div>',
                f'<div class="panel"><h3>{html_escape(row.get("base_model"))}</h3>{render_image_cell(str(row.get("base_generated_path", "")), path, "base")}</div>',
                f'<div class="panel"><h3>{html_escape(row.get("target_model"))}</h3>{render_image_cell(str(row.get("target_generated_path", "")), path, "target")}</div>',
                "</div>",
                "</section>",
            ]
        )
    parts.extend(["</body>", "</html>"])
    with open(path, "w", encoding="utf-8") as outfile:
        outfile.write("\n".join(parts) + "\n")


def source_dir_name_for_record(record: dict[str, Any]) -> str:
    image_source = infer_image_source(record.get("image_path"))
    if image_source in SOURCE_DIRS:
        return image_source

    image_path = record.get("image_path")
    if isinstance(image_path, str) and image_path:
        parent_name = os.path.basename(os.path.dirname(normalize_path_for_report(image_path)))
        if parent_name:
            return parent_name
    return "other"


def materialize_subset_dataset(
    selected_by_type: dict[str, set[str]],
    instruction_dir: str,
    subset_output_dir: str,
) -> dict[str, Any]:
    subset_root = os.path.abspath(subset_output_dir)
    instructions_out_dir = os.path.join(subset_root, "instructions")

    ensure_dir(os.path.join(subset_root, "pexels_real"))
    ensure_dir(os.path.join(subset_root, "nano_poster"))
    ensure_dir(instructions_out_dir)

    stats: dict[str, Any] = {
        "subset_output_dir": subset_root,
        "instructions": {},
        "copied_images": 0,
        "missing_images": 0,
        "image_dirs": set(),
    }
    copied_destinations: set[str] = set()

    for edit_type in EDIT_TYPE_ORDER:
        selected_filenames = selected_by_type.get(edit_type, set())
        records = load_instruction_records(instruction_dir, edit_type)
        subset_records: list[dict[str, Any]] = []

        for record in records:
            filename = record.get("image_filename")
            if not isinstance(filename, str) or filename not in selected_filenames:
                continue

            source_dir_name = source_dir_name_for_record(record)
            stats["image_dirs"].add(source_dir_name)
            source_image_path = record.get("image_path")
            source_image_path = str(source_image_path) if isinstance(source_image_path, str) else ""
            resolved_source_path = source_image_path
            if resolved_source_path and not os.path.isabs(resolved_source_path):
                resolved_source_path = os.path.abspath(resolved_source_path)

            dest_dir = os.path.join(subset_root, source_dir_name)
            ensure_dir(dest_dir)
            dest_path = os.path.join(dest_dir, os.path.basename(source_image_path or filename))

            if resolved_source_path and os.path.exists(resolved_source_path):
                if dest_path not in copied_destinations:
                    shutil.copy2(resolved_source_path, dest_path)
                    copied_destinations.add(dest_path)
                    stats["copied_images"] += 1
            else:
                stats["missing_images"] += 1

            subset_record = dict(record)
            subset_record["image_path"] = normalize_path_for_report(
                os.path.relpath(dest_path, os.getcwd())
            )
            subset_records.append(subset_record)

        out_path = os.path.join(instructions_out_dir, f"step2_{edit_type}.jsonl")
        write_jsonl(out_path, subset_records)
        stats["instructions"][edit_type] = {
            "path": out_path,
            "records": len(subset_records),
        }

    stats["image_dirs"] = sorted(stats["image_dirs"])
    return stats


def build_report(
    model_summaries: list[dict[str, Any]],
    subset_model_summaries: list[dict[str, Any]],
    selection_stats: dict[str, dict[str, int]],
    top_selected_by_type: dict[str, list[dict[str, Any]]],
    subset_source_stats_by_type: dict[str, dict[str, Any]],
    unique_subset_source_stats: dict[str, Any],
    eval_root: str,
    instruction_dir: str,
    args: argparse.Namespace,
) -> str:
    lines = [
        "Evaluation Summary Report",
        f"- eval_root: {eval_root}",
        f"- instruction_dir: {instruction_dir}",
        "",
        "Subset Selection Config",
        f"- subset_quota_add: {args.subset_quota_add}",
        f"- subset_quota_remove: {args.subset_quota_remove}",
        f"- subset_quota_replace: {args.subset_quota_replace}",
        f"- subset_quota_hybrid: {args.subset_quota_hybrid}",
        f"- subset_selection_models: {', '.join(args.subset_selection_models)}",
        f"- mean_weight: {args.mean_weight}",
        f"- gap_weight: {args.gap_weight}",
        f"- easy_mean_threshold: {args.easy_mean_threshold}",
        f"- easy_gap_threshold: {args.easy_gap_threshold}",
        "",
    ]

    full_completeness_headers = ["Model", "Type", "Expected", "VQA", "BG", "VQA Complete", "BG Complete", "Complete"]
    full_completeness_rows = build_completeness_rows(model_summaries)
    full_summary_headers, full_summary_rows = build_summary_rows(model_summaries)

    subset_selection_headers = ["Type", "Total", "Missing Eval", "Filtered Easy", "Available", "Selected", "Quota"]
    subset_selection_rows = build_subset_selection_rows(selection_stats)
    subset_summary_headers, subset_summary_rows = build_subset_summary_rows(subset_model_summaries)
    subset_source_headers = [
        "Type",
        "Selected",
        "Pexels Real Count",
        "Pexels Real Ratio",
        "Nano Poster Count",
        "Nano Poster Ratio",
        "Other Count",
        "Other Ratio",
    ]
    subset_source_rows = build_subset_source_rows(subset_source_stats_by_type)
    unique_subset_source_headers = [
        "Scope",
        "Unique Images",
        "Pexels Real Count",
        "Pexels Real Ratio",
        "Nano Poster Count",
        "Nano Poster Ratio",
        "Other Count",
        "Other Ratio",
    ]
    unique_subset_source_rows = build_unique_subset_source_rows(unique_subset_source_stats)

    lines.append("[Full Completeness]")
    lines.append(make_table(full_completeness_headers, full_completeness_rows))
    lines.append("")
    lines.append("[Full Summary]")
    lines.append(make_table(full_summary_headers, full_summary_rows))
    lines.append("")
    lines.append("[Subset Selection]")
    lines.append(make_table(subset_selection_headers, subset_selection_rows))
    lines.append("")
    lines.append("[Subset Summary]")
    lines.append(make_table(subset_summary_headers, subset_summary_rows))
    lines.append("")
    lines.append("[Subset Source Directory Counts]")
    lines.append(make_table(subset_source_headers, subset_source_rows))
    lines.append("")
    lines.append("[Unique Subset Source Image Counts]")
    lines.append(make_table(unique_subset_source_headers, unique_subset_source_rows))
    lines.append("")

    top_selected_headers = ["Rank", "Filename", "Source", "Select Score", "Mean Score", "Gap Score"]
    for edit_type in EDIT_TYPE_ORDER:
        lines.append(f"[Top Selected Samples: {edit_type}]")
        selected_items = top_selected_by_type.get(edit_type, [])
        if not selected_items:
            lines.append("No selected samples")
        else:
            lines.append(make_table(top_selected_headers, build_top_selected_rows(selected_items)))
        lines.append("")

    return "\n".join(lines) + "\n"


def validate_args(args: argparse.Namespace) -> None:
    if not os.path.isdir(args.eval_root):
        raise ValueError(f"Evaluation root not found: {args.eval_root}")
    if not os.path.isdir(args.instruction_dir):
        raise ValueError(f"Instruction directory not found: {args.instruction_dir}")

    quotas = [args.subset_quota_add, args.subset_quota_remove, args.subset_quota_replace, args.subset_quota_hybrid]
    if any(quota < 0 for quota in quotas):
        raise ValueError("All subset quotas must be >= 0")

    if args.mean_weight < 0 or args.gap_weight < 0:
        raise ValueError("mean-weight and gap-weight must be >= 0")
    if args.mean_weight == 0 and args.gap_weight == 0:
        raise ValueError("At least one of mean-weight or gap-weight must be > 0")

    if not 0.0 <= args.easy_mean_threshold <= 1.0:
        raise ValueError("easy-mean-threshold must be between 0 and 1")
    if not 0.0 <= args.easy_gap_threshold <= 1.0:
        raise ValueError("easy-gap-threshold must be between 0 and 1")

    args.subset_selection_models = normalize_model_names(args.subset_selection_models)
    if not args.subset_selection_models:
        raise ValueError("subset-selection-models must contain at least one model")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize model evaluation results and subset results across edit types",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 step4_get_overall_score_subset.py --eval-root benchmark/evaluations --instruction-dir benchmark/instructions
  python3 step4_get_overall_score_subset.py --subset-quota-add 50 --subset-quota-remove 50 --subset-quota-replace 50 --subset-quota-hybrid 50
  python3 step4_get_overall_score_subset.py --subset-selection-models nanopro seedream4p5 seedream4p0 qwen firered1p0
        """,
    )
    parser.add_argument(
        "--eval-root",
        default="benchmark/evaluations",
        help="Root directory containing per-model evaluation folders",
    )
    parser.add_argument(
        "--instruction-dir",
        default="benchmark/instructions",
        help="Directory containing step2_{edit_type}.jsonl files",
    )
    parser.add_argument(
        "--output-txt",
        default="results/model_summary_subset.txt",
        help="Path to output txt report",
    )
    parser.add_argument("--subset-quota-add", type=int, default=0, help="Subset keep count for add")
    parser.add_argument("--subset-quota-remove", type=int, default=0, help="Subset keep count for remove")
    parser.add_argument("--subset-quota-replace", type=int, default=0, help="Subset keep count for replace")
    parser.add_argument("--subset-quota-hybrid", type=int, default=0, help="Subset keep count for hybrid")
    parser.add_argument(
        "--subset-selection-models",
        nargs="+",
        default=DEFAULT_SUBSET_SELECTION_MODELS,
        help=(
            "Models used as the completeness standard when selecting subset samples. "
            "Supports space-separated names and comma-separated values."
        ),
    )
    parser.add_argument(
        "--mean-weight",
        type=float,
        default=0.7,
        help="Weight for difficulty term (1 - mean_score)",
    )
    parser.add_argument(
        "--gap-weight",
        type=float,
        default=0.3,
        help="Weight for model-gap term",
    )
    parser.add_argument(
        "--easy-mean-threshold",
        type=float,
        default=0.95,
        help="Filter samples above this mean score when gap is also low",
    )
    parser.add_argument(
        "--easy-gap-threshold",
        type=float,
        default=0.05,
        help="Filter samples below this gap score when mean is also high",
    )
    parser.add_argument(
        "--compare-base-model",
        default=None,
        help="Optional base model for pairwise subset comparison, e.g. qwen",
    )
    parser.add_argument(
        "--compare-target-model",
        default=None,
        help="Optional target model for pairwise subset comparison",
    )
    parser.add_argument(
        "--compare-base-max-overall",
        type=float,
        default=0.55,
        help="Keep pairwise samples only when base model overall is <= this value",
    )
    parser.add_argument(
        "--compare-target-min-overall",
        type=float,
        default=0.80,
        help="Keep pairwise samples only when target model overall is >= this value",
    )
    parser.add_argument(
        "--compare-min-delta-overall",
        type=float,
        default=0.25,
        help="Keep pairwise samples only when target-base overall delta is >= this value",
    )
    parser.add_argument(
        "--compare-top-k",
        type=int,
        default=50,
        help="Maximum pairwise samples to output. Use 0 to keep all matches.",
    )
    parser.add_argument(
        "--compare-output-jsonl",
        default=None,
        help="Optional JSONL path for pairwise subset comparison results",
    )
    parser.add_argument(
        "--compare-output-html",
        default=None,
        help="Optional HTML path for visualizing pairwise subset comparison results",
    )
    parser.add_argument(
        "--generated-root",
        default="benchmark/generated",
        help="Root directory containing per-model generated images",
    )
    parser.add_argument(
        "--subset-output-dir",
        default=None,
        help=(
            "Optional directory to materialize selected subset images and subset-only "
            "step2 instruction JSONL files. Example: sub_images"
        ),
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        validate_args(args)
        instruction_counts = load_instruction_counts(args.instruction_dir)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    models = discover_models(args.eval_root)
    if not models:
        print(f"Error: No model directories found under {args.eval_root}")
        sys.exit(1)

    missing_selection_models = [model for model in args.subset_selection_models if model not in models]
    if missing_selection_models:
        print(
            "Error: subset selection models not found under "
            f"{args.eval_root}: {', '.join(missing_selection_models)}"
        )
        sys.exit(1)

    compare_models = [model for model in [args.compare_base_model, args.compare_target_model] if model]
    missing_compare_models = [model for model in compare_models if model not in models]
    if missing_compare_models:
        print(
            "Error: compare models not found under "
            f"{args.eval_root}: {', '.join(missing_compare_models)}"
        )
        sys.exit(1)

    model_summaries = [build_model_summary(model, args.eval_root, instruction_counts) for model in models]

    quotas = {
        "add": args.subset_quota_add,
        "remove": args.subset_quota_remove,
        "replace": args.subset_quota_replace,
        "hybrid": args.subset_quota_hybrid,
    }

    selected_by_type: dict[str, set[str]] = {}
    selection_stats: dict[str, dict[str, int]] = {}
    selected_items_by_type: dict[str, list[dict[str, Any]]] = {}
    top_selected_by_type: dict[str, list[dict[str, Any]]] = {}
    subset_source_stats_by_type: dict[str, dict[str, Any]] = {}
    model_indices: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for model in models:
        model_indices[model] = {}

    for edit_type in EDIT_TYPE_ORDER:
        instruction_records = load_instruction_records(args.instruction_dir, edit_type)
        per_model_indices: dict[str, dict[str, dict[str, float]]] = {}
        for model in models:
            indices = load_evaluation_index(args.eval_root, model, edit_type)
            model_indices[model][edit_type] = indices
            if model in args.subset_selection_models:
                per_model_indices[model] = indices

        selected_filenames, stats, selected_items = select_subset_for_type(
            instruction_records=instruction_records,
            model_indices=per_model_indices,
            quota=quotas[edit_type],
            mean_weight=args.mean_weight,
            gap_weight=args.gap_weight,
            easy_mean_threshold=args.easy_mean_threshold,
            easy_gap_threshold=args.easy_gap_threshold,
        )
        selected_by_type[edit_type] = selected_filenames
        selection_stats[edit_type] = stats
        selected_items_by_type[edit_type] = selected_items
        top_selected_by_type[edit_type] = selected_items[:10]
        subset_source_stats_by_type[edit_type] = build_subset_source_stats(selected_items)

    unique_subset_source_stats = build_unique_subset_source_stats(selected_items_by_type)

    subset_model_summaries = [
        compute_subset_model_summary(model, model_indices[model], selected_by_type)
        for model in models
    ]

    report_text = build_report(
        model_summaries=model_summaries,
        subset_model_summaries=subset_model_summaries,
        selection_stats=selection_stats,
        top_selected_by_type=top_selected_by_type,
        subset_source_stats_by_type=subset_source_stats_by_type,
        unique_subset_source_stats=unique_subset_source_stats,
        eval_root=args.eval_root,
        instruction_dir=args.instruction_dir,
        args=args,
    )

    output_path = args.output_txt
    ensure_dir(os.path.dirname(os.path.abspath(output_path)) or ".")
    try:
        with open(output_path, "w", encoding="utf-8") as outfile:
            outfile.write(report_text)
    except OSError as exc:
        print(f"Error: Failed to write txt report: {exc}")
        sys.exit(1)

    print(f"Saved report to {output_path}")

    if args.subset_output_dir:
        subset_dataset_stats = materialize_subset_dataset(
            selected_by_type=selected_by_type,
            instruction_dir=args.instruction_dir,
            subset_output_dir=args.subset_output_dir,
        )
        print(f"Saved subset dataset to {subset_dataset_stats['subset_output_dir']}")
        print(f"Copied subset images: {subset_dataset_stats['copied_images']}")
        if subset_dataset_stats["missing_images"]:
            print(f"Missing source images: {subset_dataset_stats['missing_images']}")
        for edit_type in EDIT_TYPE_ORDER:
            info = subset_dataset_stats["instructions"][edit_type]
            print(f"Subset {edit_type}: {info['records']} records -> {info['path']}")

    if args.compare_base_model or args.compare_target_model:
        if not args.compare_base_model or not args.compare_target_model:
            print("Error: --compare-base-model and --compare-target-model must be provided together")
            sys.exit(1)

        instruction_index = load_instruction_index_by_type(args.instruction_dir)
        compare_rows = compare_subset_models(
            selected_by_type=selected_by_type,
            model_indices=model_indices,
            instruction_index=instruction_index,
            args=args,
        )
        print(
            "Pairwise subset matches: "
            f"{len(compare_rows)} "
            f"({args.compare_base_model} <= {args.compare_base_max_overall}, "
            f"{args.compare_target_model} >= {args.compare_target_min_overall}, "
            f"delta >= {args.compare_min_delta_overall})"
        )
        if args.compare_output_jsonl:
            write_jsonl(args.compare_output_jsonl, compare_rows)
            print(f"Saved pairwise JSONL to {args.compare_output_jsonl}")
        if args.compare_output_html:
            write_compare_html(args.compare_output_html, compare_rows, args)
            print(f"Saved pairwise HTML to {args.compare_output_html}")


if __name__ == "__main__":
    main()
