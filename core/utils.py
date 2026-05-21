"""Shared utility functions for TEBench."""

import os
import json
import base64
import threading
from typing import Optional, Set, List


def encode_image_to_base64(image_path: str) -> Optional[str]:
    """Encode image file to base64 string."""
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"[Error] Encoding image {image_path}: {e}")
        return None


def get_processed_filenames(output_path: str) -> Set[str]:
    """
    Get set of already processed filenames from output file.
    Used for resume capability.
    """
    processed = set()
    if not os.path.exists(output_path):
        return processed
    
    try:
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    filename = data.get("image_filename")
                    if not filename:
                        filename = data.get("original_data", {}).get("image_filename")
                    if filename:
                        processed.add(filename)
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"[Warning] Error reading progress file: {e}")
    
    return processed


def write_jsonl_line(file_handle, data: dict, lock: Optional[threading.Lock] = None):
    """Write a single JSON line to file with optional thread safety."""
    line = json.dumps(data, ensure_ascii=False) + "\n"
    if lock:
        with lock:
            file_handle.write(line)
            file_handle.flush()
    else:
        file_handle.write(line)
        file_handle.flush()


def load_jsonl_lines(file_path: str) -> List[dict]:
    """Load all lines from a JSONL file."""
    lines = []
    if not os.path.exists(file_path):
        return lines
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                lines.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return lines


def ensure_dir(path: str):
    """Ensure directory exists."""
    os.makedirs(path, exist_ok=True)
