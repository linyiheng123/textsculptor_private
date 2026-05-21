"""Replace text edit type implementation for Step2 instruction generation."""

from typing import Any, List, Optional

from core.models import ReplaceEdit
from edit_types.base import EditType, register_edit_type


class ReplaceEditType(EditType):
    """Replace text edit type."""

    DIFFICULTY_DISTRIBUTION = {}

    SYSTEM_PROMPT = """You are an expert in image editing and OCR-aware instruction writing.
Your task is to analyze the provided image and OCR sentences, then generate exactly one natural-language editing instruction for a REPLACE task.

    Return a valid JSON object with this structure only:
    {{
        "instruction": "<one clear instruction>",
        "replace_targets": [
            {{
                "source_text": "<exact text to replace>",
                "target_text": "<new replacement text>"
            }}
        ]
    }}

Requirements:
1. The instruction must ask for replacing {edit_count_text} different text targets in the image.
2. Replacement targets may be full OCR sentences or only partial text spans inside a sentence.
3. If editing part of a sentence, the instruction should make that local edit explicit.
4. Choose only clear, legible English text from the image. Avoid blurred or tiny text.
5. The instruction should specify both what to replace and what new text to use for each target.
6. Keep the instruction self-contained and practical for image editing.
    7. The number of replace_targets must exactly match the requested number of text targets.
    8. Each replace_targets item must contain source_text and target_text.
    9. All mentioned text must be English only.
"""

    @property
    def name(self) -> str:
        return "replace"

    @property
    def edit_key(self) -> str:
        return "edit_replace"

    @property
    def model_class(self):
        return ReplaceEdit

    def get_system_prompt(self, difficulty: Optional[str] = None, **kwargs) -> str:
        edit_count = kwargs.get("edit_count")
        if isinstance(edit_count, int) and edit_count > 0:
            edit_count_text = f"{edit_count}"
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
            and isinstance(item.get("target_text"), str)
            and bool(item.get("target_text").strip())
        )

    def validate_edit_data(self, edit_data: dict) -> bool:
        instruction = edit_data.get("instruction")
        replace_targets = edit_data.get("replace_targets")
        return (
            isinstance(instruction, str)
            and bool(instruction.strip())
            and isinstance(replace_targets, list)
            and bool(replace_targets)
            and all(self._is_valid_target(item) for item in replace_targets)
        )

    def post_process(self, edit_data: dict, original_ocr: List[str], difficulty: Optional[str] = None) -> dict:
        return edit_data


register_edit_type(ReplaceEditType())
