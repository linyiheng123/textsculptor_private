"""Base class for metrics (Step4)."""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from core.models import EditBase


class BaseMetric(ABC):
    """Abstract base class for evaluation metrics."""
    
    # Metric name
    name: str = ""
    
    # List of edit types this metric supports
    supported_edit_types: List[str] = []
    
    def __init__(self, max_workers: int = 8):
        self.max_workers = max_workers
    
    @abstractmethod
    def calculate(
        self,
        original_image_path: str,
        edited_image_path: str,
        edit_data: EditBase
    ) -> Dict[str, Any]:
        """
        Calculate metric scores.
        
        Args:
            original_image_path: Path to original image
            edited_image_path: Path to edited image
            edit_data: Edit data (ReplaceEdit, AddEdit, etc.)
        
        Returns:
            Dictionary of metric scores
        """
        pass
    
    def supports_edit_type(self, edit_type: str) -> bool:
        """Check if this metric supports the given edit type."""
        return edit_type in self.supported_edit_types
    
    def get_required_fields(self) -> List[str]:
        """Get list of required fields from edit data."""
        return ["instruction", "expected_ocr_sentences"]
    
    def validate_edit_data(self, edit_data: EditBase) -> bool:
        """Validate that edit data has all required fields."""
        data_dict = edit_data.dict() if hasattr(edit_data, 'dict') else edit_data
        return all(
            field in data_dict and data_dict[field] is not None 
            for field in self.get_required_fields()
        )
