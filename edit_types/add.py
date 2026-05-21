"""Add text edit type implementation for Step2 instruction generation."""

from typing import Any, List, Optional

from core.models import AddEdit
from edit_types.base import EditType, register_edit_type


class AddEditType(EditType):
    """Add text edit type."""

    DIFFICULTY_DISTRIBUTION = {}

    SYSTEM_PROMPT = """You are an expert in image editing and OCR-aware instruction writing.
Your task is to analyze the provided image and OCR sentences, then generate exactly one natural-language editing instruction for an ADD task.

    Return a valid JSON object with this structure only:
    {{
        "instruction": "<one clear instruction>",
        "add_targets": [
            {{
                "added_text": "<exact text to add>"
            }}
        ]
    }}

Requirements:
1. The instruction must ask for adding exactly {edit_count_text} different text targets in the image.
2. Some additions may be placed on blank areas or blank physical carriers.
3. Some additions may be inserted directly into existing text content.
4. For real-world photos, any newly added text in empty areas must be placed on a realistic physical carrier or surface.
5. The instruction should clearly describe what text to add and where or how to add it.
6. Choose only clear, visually plausible English text additions.
    7. The number of add_targets must exactly match the requested number of text additions.
    8. Each add_targets item must contain added_text only.
    9. All mentioned text must be English only.
"""

    @property
    def name(self) -> str:
        return "add"

    @property
    def edit_key(self) -> str:
        return "edit_add"

    @property
    def model_class(self):
        return AddEdit

    def get_system_prompt(self, difficulty: Optional[str] = None, **kwargs) -> str:
        edit_count = kwargs.get("edit_count")
        if isinstance(edit_count, int) and edit_count > 0:
            edit_count_text = str(edit_count)
        else:
            edit_count_text = "3"
        return self.SYSTEM_PROMPT.format(edit_count_text=edit_count_text)

    def compute_expected_ocr(self, original_ocr: List[str], edit_data: dict) -> List[str]:
        return []

    def _is_valid_target(self, item: Any) -> bool:
        return (
            isinstance(item, dict)
            and isinstance(item.get("added_text"), str)
            and bool(item.get("added_text").strip())
        )

    def validate_edit_data(self, edit_data: dict) -> bool:
        instruction = edit_data.get("instruction")
        add_targets = edit_data.get("add_targets")
        return (
            isinstance(instruction, str)
            and bool(instruction.strip())
            and isinstance(add_targets, list)
            and bool(add_targets)
            and all(self._is_valid_target(item) for item in add_targets)
        )

    def post_process(
        self,
        edit_data: dict,
        original_ocr: List[str],
        difficulty: Optional[str] = None,
        add_type: Optional[str] = None,
    ) -> dict:
        return edit_data


register_edit_type(AddEditType())
