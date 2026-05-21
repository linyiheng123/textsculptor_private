"""Remove text edit type implementation for Step2 instruction generation."""

from typing import Any, List, Optional

from core.models import RemoveEdit
from edit_types.base import EditType, register_edit_type


class RemoveEditType(EditType):
    """Remove text edit type."""

    DIFFICULTY_DISTRIBUTION = {}

    SYSTEM_PROMPT = """You are an expert in image editing and OCR-aware instruction writing.
Your task is to analyze the provided image and OCR sentences, then generate exactly one natural-language editing instruction for a REMOVE task.

    Return a valid JSON object with this structure only:
    {{
        "instruction": "<one clear instruction>",
        "remove_targets": [
            {{
                "source_text": "<exact text to remove>"
            }}
        ]
    }}

Requirements:
1. The instruction must ask for removing {edit_count_text} different text targets in the image.
2. Removal targets may be full OCR sentences or only partial text spans inside a sentence.
3. If editing part of a sentence, the instruction should make that local deletion explicit.
4. Choose only clear, legible English text from the image. Avoid blurred or tiny text.
5. The instruction should be self-contained and practical for image editing.
    6. The number of remove_targets must exactly match the requested number of text targets.
    7. Each remove_targets item must contain source_text only.
    8. All mentioned text must be English only.
"""

    @property
    def name(self) -> str:
        return "remove"

    @property
    def edit_key(self) -> str:
        return "edit_remove"

    @property
    def model_class(self):
        return RemoveEdit

    def get_system_prompt(self, difficulty: Optional[str] = None, **kwargs) -> str:
        edit_count = kwargs.get("edit_count")
        if isinstance(edit_count, int) and edit_count >= 0:
            edit_count_text = str(edit_count)
        else:
            edit_count_text = "3 to 5"
        return self.SYSTEM_PROMPT.format(edit_count_text=edit_count_text)

    def compute_expected_ocr(self, original_ocr: List[str], edit_data: dict) -> List[str]:
        return []

    def _is_valid_target(self, item: Any) -> bool:
        return (
            isinstance(item, dict)
            and isinstance(item.get("source_text"), str)
            and bool(item.get("source_text").strip())
        )

    def validate_edit_data(self, edit_data: dict) -> bool:
        instruction = edit_data.get("instruction")
        remove_targets = edit_data.get("remove_targets")
        return (
            isinstance(instruction, str)
            and bool(instruction.strip())
            and isinstance(remove_targets, list)
            and bool(remove_targets)
            and all(self._is_valid_target(item) for item in remove_targets)
        )

    def post_process(self, edit_data: dict, original_ocr: List[str], difficulty: Optional[str] = None) -> dict:
        return edit_data


register_edit_type(RemoveEditType())
