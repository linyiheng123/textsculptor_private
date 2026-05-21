"""Core data models for TEBench using Pydantic for validation."""

from typing import List, Optional, Literal, Union
from pydantic import BaseModel, Field


class OriginalData(BaseModel):
    """Step1 OCR output data structure."""
    image_path: str
    image_filename: str
    ocr_sentences: List[str]
    label: Optional[str] = None
    misspelling_evidence: Optional[List[dict]] = None


class EditBase(BaseModel):
    """Base class for all edit types."""
    instruction: str = Field(..., description="Human-readable editing instruction")
    expected_ocr_sentences: List[str] = Field(..., description="Expected OCR output after editing")
    
    class Config:
        extra = "allow"  # Allow additional fields for specific edit types


class ReplaceEdit(EditBase):
    """Replace text edit type."""
    edit_type: Literal["replace"] = "replace"
    original_text: str = Field(..., description="Exact text being replaced")
    new_text: str = Field(..., description="The replacement text")
    difficulty_level: Literal["easy", "medium", "hard"] = Field(..., description="Difficulty level")


class AddEdit(EditBase):
    """Add text edit type."""
    edit_type: Literal["add"] = "add"
    # add_type: Literal["blank", "insert"] = Field(..., description="Type of add operation")
    added_text: str = Field(..., description="Text being added")
    new_text: str = Field(..., description="Complete resulting text")
    original_sentence: Optional[str] = Field(None, description="Original sentence (for insert type)")
    difficulty_level: Literal["easy", "medium", "hard"] = Field(..., description="Difficulty level")


class RemoveEdit(EditBase):
    """Remove text edit type with difficulty levels."""
    edit_type: Literal["remove"] = "remove"
    removed_texts: List[str] = Field(..., description="List of text fragments being removed")
    difficulty_level: Literal["easy", "medium", "hard"] = Field(..., description="Difficulty level")
    # Medium/Hard specific fields
    original_sentence: Optional[str] = Field(None, description="Original sentence for medium difficulty (partial removal)")
    original_sentences: Optional[List[str]] = Field(None, description="Original sentences for hard difficulty (multiple partial removals)")


class ExtractEdit(EditBase):
    """Extract text to new background edit type."""
    edit_type: Literal["extract"] = "extract"
    target_text: str = Field(..., description="Exact text to extract")
    background_color: str = Field(..., description="Background color for extracted text")


class HybridEdit(EditBase):
    """Hybrid edit type: a single instruction combining remove + replace + add."""
    edit_type: Literal["hybrid"] = "hybrid"
    # Remove sub-operation
    removed_texts: List[str] = Field(..., description="Texts to remove")
    remove_original_sentence: Optional[str] = Field(None, description="Source sentence for partial remove")
    # Replace sub-operation
    replace_original_text: str = Field(..., description="Text to replace")
    replace_new_text: str = Field(..., description="Replacement text")
    # Add sub-operation
    added_text: str = Field(..., description="Text to add")
    add_new_text: str = Field(..., description="Complete text after add")
    add_type: Literal["blank", "insert"] = Field(..., description="blank=new area, insert=into existing sentence")
    add_original_sentence: Optional[str] = Field(None, description="Source sentence for insert type add")


class HybridEdit(EditBase):
    """Hybrid edit type: a single instruction combining remove + replace + add."""
    edit_type: Literal["hybrid"] = "hybrid"
    expected_ocr_sentences: List[str] = Field(default_factory=list)


class AttributionEdit(EditBase):
    """Text attribution change edit type."""
    edit_type: Literal["attribution"] = "attribution"
    target_text: str = Field(..., description="Text to modify")
    target_attribute: str = Field(..., description="New attribute value")
    attribute_type: Literal["color", "angle", "position", "material", "size", "font"] = Field(
        ..., description="Type of attribute being changed"
    )


# Union type for all edit types
EditTypeUnion = Union[ReplaceEdit, AddEdit, RemoveEdit, ExtractEdit, AttributionEdit, HybridEdit]


class GeneratedEdits(BaseModel):
    """Container for all generated edits."""
    edit_replace: Optional[ReplaceEdit] = None
    edit_add: Optional[AddEdit] = None
    edit_remove: Optional[RemoveEdit] = None
    edit_extract: Optional[ExtractEdit] = None
    edit_color: Optional[AttributionEdit] = None
    edit_angle: Optional[AttributionEdit] = None
    edit_position: Optional[AttributionEdit] = None
    edit_material: Optional[AttributionEdit] = None
    edit_size: Optional[AttributionEdit] = None
    edit_font: Optional[AttributionEdit] = None

    edit_hybrid: Optional[HybridEdit] = None


class Step2Output(BaseModel):
    """Complete Step2 output structure."""
    original_data: OriginalData
    generated_edits: GeneratedEdits

