"""Edit types package initialization."""

# Import base classes
from edit_types.base import EditType, register_edit_type, get_edit_type, list_edit_types, discover_edit_type_from_data

# Import and register all edit types
# This ensures they are registered when the package is imported
from edit_types import replace
from edit_types import add
from edit_types import remove
from edit_types import extract
from edit_types import attribution
from edit_types import hybrid

__all__ = [
    'EditType',
    'register_edit_type',
    'get_edit_type',
    'list_edit_types',
    'discover_edit_type_from_data',
]
