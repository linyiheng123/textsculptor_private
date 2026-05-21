"""Core package initialization."""

from core.models import (
    OriginalData,
    EditBase,
    ReplaceEdit,
    AddEdit,
    RemoveEdit,
    ExtractEdit,
    AttributionEdit,
    GeneratedEdits,
    Step2Output,
)

from core.utils import (
    encode_image_to_base64,
    get_processed_filenames,
    write_jsonl_line,
    load_jsonl_lines,
    ensure_dir,
)

__all__ = [
    # Models
    'OriginalData',
    'EditBase',
    'ReplaceEdit',
    'AddEdit',
    'RemoveEdit',
    'ExtractEdit',
    'AttributionEdit',
    'GeneratedEdits',
    'Step2Output',
    # Utils
    'encode_image_to_base64',
    'get_processed_filenames',
    'write_jsonl_line',
    'load_jsonl_lines',
    'ensure_dir',
]
