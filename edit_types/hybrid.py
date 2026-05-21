"""Hybrid edit type implementation for Step2 instruction generation."""

from typing import Any, List, Optional

from core.models import HybridEdit
from edit_types.base import EditType, register_edit_type


class HybridEditType(EditType):
    """Hybrid edit type."""

    DIFFICULTY_DISTRIBUTION = {}

    SYSTEM_PROMPT = """You are an expert in image editing and OCR-aware instruction writing.
Your task is to analyze the provided image and OCR sentences, then generate exactly one natural-language editing instruction for a HYBRID task.

Return a valid JSON object with this structure only:
{
    "instruction": "<one clear instruction>",
    "replace_targets": [
        {
            "source_text": "<exact text to replace>",
            "target_text": "<new replacement text>"
        }
    ],
    "add_targets": [
        {
            "added_text": "<exact text to add>"
        }
    ],
    "remove_targets": [
        {
            "source_text": "<exact text to remove>"
        }
    ]
}

Requirements:
1. The instruction must combine remove, replace, and add operations in one coherent request.
2. Generate exactly one replace target, exactly one remove target, and exactly one add target.
3. Replace and remove operations may target a full OCR sentence or a partial text span inside a sentence when that is feasible.
4. Use different text targets for different operations whenever possible.
5. Add operations may place text on blank carriers or blank areas, and may also be inserted into existing text.
6. Choose only clear, legible English text. Avoid blurred or tiny text.
7. The instruction should clearly describe what to remove, what to replace and with what, and what new text to add.
8. Each replace_targets item must contain source_text and target_text.
9. Each add_targets item must contain added_text only.
10. Each remove_targets item must contain source_text only.
11. All mentioned text must be English only.
"""

    @property
    def name(self) -> str:
        return "hybrid"

    @property
    def edit_key(self) -> str:
        return "edit_hybrid"

    @property
    def model_class(self):
        return HybridEdit

    def select_difficulty(self) -> Optional[str]:
        return None

    def get_system_prompt(self, difficulty: Optional[str] = None, **kwargs) -> str:
        return self.SYSTEM_PROMPT

    def compute_expected_ocr(self, original_ocr: List[str], edit_data: dict) -> List[str]:
        return []

    def _is_valid_replace_target(self, item: Any) -> bool:
        return (
            isinstance(item, dict)
            and isinstance(item.get("source_text"), str)
            and bool(item.get("source_text").strip())
            and isinstance(item.get("target_text"), str)
            and bool(item.get("target_text").strip())
        )

    def _is_valid_add_target(self, item: Any) -> bool:
        return (
            isinstance(item, dict)
            and isinstance(item.get("added_text"), str)
            and bool(item.get("added_text").strip())
        )

    def _is_valid_remove_target(self, item: Any) -> bool:
        return (
            isinstance(item, dict)
            and isinstance(item.get("source_text"), str)
            and bool(item.get("source_text").strip())
        )

    def validate_edit_data(self, edit_data: dict) -> bool:
        instruction = edit_data.get("instruction")
        replace_targets = edit_data.get("replace_targets")
        add_targets = edit_data.get("add_targets")
        remove_targets = edit_data.get("remove_targets")
        return (
            isinstance(instruction, str)
            and bool(instruction.strip())
            and isinstance(replace_targets, list)
            and len(replace_targets) == 1
            and all(self._is_valid_replace_target(item) for item in replace_targets)
            and isinstance(add_targets, list)
            and len(add_targets) == 1
            and all(self._is_valid_add_target(item) for item in add_targets)
            and isinstance(remove_targets, list)
            and len(remove_targets) == 1
            and all(self._is_valid_remove_target(item) for item in remove_targets)
        )

    def post_process(self, edit_data: dict, original_ocr: List[str], difficulty: Optional[str] = None, **kwargs) -> dict:
        return edit_data


register_edit_type(HybridEditType())
