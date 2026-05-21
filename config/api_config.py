"""API configuration management for TEBench.

This module centralizes all API configurations including:
- Image generation models (Seedream, NanoPro, Qwen)
- OCR/Evaluation models (GPT-4o, GPT-4.1-mini, GPT-5.2)

Usage:
    from config import get_api_config, get_random_api_key
    
    # Get configuration for Seedream 4.0
    config = get_api_config("seedream4.0")
    base_url = config["base_url"]
    model_id = config["model_id"]
    api_key = get_random_api_key("seedream4.0")
    
    # Get configuration for Qwen (local GPU model)
    config = get_api_config("qwen")
    model_id = config["model_id"]
    inference_params = config["inference"]
"""

import random
from typing import Dict, Any, Optional


# =============================================================================
# API CONFIGURATIONS
# =============================================================================

API_CONFIGS: Dict[str, Dict[str, Any]] = {
    # =========================================================================
    # Image Generation Models (Step 3)
    # =========================================================================
    
    "seedream4p0": {
        "type": "image_generation",
        "provider": "seedream",
        "base_url": "https://ark-ap-southeast.byteintl.net/api/v3",
        "model_id": "ep-20251028170626-d5sql",
        "keys": [
            "26f80494-c119-4e7c-b16f-ec2d16b31520",
            # Add more keys here for load balancing
        ],
        "max_workers": 8,
        "description": "Seedream 4.0 image generation model",
    },
    
    "seedream4p5": {
        "type": "image_generation",
        "provider": "seedream",
        "base_url": "https://ark-ap-southeast.byteintl.net/api/v3",
        "model_id": "ep-20251215203451-d48v4",
        "keys": [
            "26f80494-c119-4e7c-b16f-ec2d16b31520",
            # Add more keys here for load balancing
        ],
        "max_workers": 8,
        "description": "Seedream 4.5 image generation model",
    },
    
    "nanopro": {
        "type": "image_generation",
        "provider": "gemini",
        "base_url": "https://search-va.byteintl.net/gpt/openapi/online/multimodal/crawl",
        "model_id": "gemini-3-pro-image-preview",
        "keys": [
            "pkA1oyeMsKD7n4DCLbNv9fvoIjIBDvG3_GPT_AK",
        ],
        "max_workers": 1,
        "description": "NanoPro (Gemini-3-Pro) image generation model",
        # NanoPro specific settings
        "image_size": "4K",
        "ratio_map": {
            "1:1": 1.0,
            "16:9": 16/9,
            "4:3": 4/3,
            "3:2": 3/2,
            "21:9": 21/9,
            "9:16": 9/16,
            "3:4": 3/4,
            "2:3": 2/3,
            "5:4": 5/4,
            "4:5": 4/5
        },
    },
    
    "qwen": {
        "type": "image_generation",
        "provider": "local",
        "model_id": "Qwen/Qwen-Image-Edit-2511",
        "torch_dtype": "bfloat16",
        # No max_workers - auto-detect GPU count at runtime
        "description": "Qwen-Image-Edit-2511 local GPU model",
        # Inference parameters (configurable)
        "inference": {
            "true_cfg_scale": 4.0,
            "negative_prompt": " ",
            "num_inference_steps": 40,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 1,
        },
    },
    "qwen2509": {
        "type": "image_generation",
        "provider": "local",
        "model_id": "Qwen/Qwen-Image-Edit-2509",
        "torch_dtype": "bfloat16",
        # No max_workers - auto-detect GPU count at runtime
        "description": "Qwen-Image-Edit-2509 local GPU model",
        # Inference parameters (configurable)
        "inference": {
            "true_cfg_scale": 4.0,
            "negative_prompt": " ",
            "num_inference_steps": 40,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 1,
        },
    },
    "firered1p0": {
        "type": "image_generation",
        "provider": "local",
        "model_id": "FireRedTeam/FireRed-Image-Edit-1.0",
        "pipeline_class": "QwenImageEditPlusPipeline",
        # No max_workers - auto-detect GPU count at runtime
        "description": "FireRed-Image-Edit-1.0 local GPU model",
        # Inference parameters (configurable)
        "inference": {
            "true_cfg_scale": 4.0,
            "negative_prompt": " ",
            "num_inference_steps": 40,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 1,
            "seed": 43,
        },
    },

    "longcat_image_edit": {
        "type": "image_generation",
        "provider": "local",
        "model_id": "meituan-longcat/LongCat-Image-Edit",
        "pipeline_class": "LongCatImageEditPipeline",
        "torch_dtype": "bfloat16",
        "description": "LongCat-Image-Edit local GPU model",
        "inference": {
            "negative_prompt": "",
            "guidance_scale": 4.5,
            "num_inference_steps": 50,
            "num_images_per_prompt": 1,
            "seed": 43,
            "generator_device": "cpu",
            "image_as_list": False,
        },
    },
    
    # =========================================================================
    # OCR / Evaluation Models (Step 4)
    # =========================================================================
    
    "gpt-4.1-mini": {
        "type": "ocr",
        "provider": "azure_openai",
        "azure_endpoint": "https://gpt-i18n.byteintl.net/gpt/openapi/online/multimodal/crawl",
        "api_version": "2024-02-15-preview",
        "model_name": "gpt-4o-2024-08-06",
        "keys": [
            "ieo1iHPqxgOIjjcUQZMoQq9mj9S0Hpd5",
            "sqCHObVY4oFWme2Skwnq0Ea1Q2uLDmpl",
            "02xAURsEnsB0z6GjcxNo6bJdymiPD1Xy",
        ],
        "max_workers": 8,
        "description": "GPT-4.1-mini for OCR - PLACEHOLDER",
    },
    
    "gpt-5.2": {
        "type": "ocr",
        "provider": "azure_openai",
        "azure_endpoint": "https://gpt-i18n.byteintl.net/gpt/openapi/online/v2/crawl", 
        "api_version": "2024-02-01",
        "model_name": "gpt-5.2-2025-12-11",
        "keys": [
            "gONTACSxJXrqIS51jsMFQ3UqaPIQv8VE_GPT_AK",  
        ],
        "max_workers": 8,
        "description": "GPT-5.2 for OCR - PLACEHOLDER",
    },
}


# =============================================================================
# CONFIGURATION MANAGEMENT FUNCTIONS
# =============================================================================

def get_api_config(api_name: str) -> Dict[str, Any]:
    """
    Get configuration for a specific API.
    
    Args:
        api_name: Name of the API (e.g., "seedream4.0", "gpt-4o")
    
    Returns:
        Dictionary containing API configuration
    
    Raises:
        ValueError: If API name is not found
    """
    if api_name not in API_CONFIGS:
        available = ", ".join(API_CONFIGS.keys())
        raise ValueError(f"Unknown API: {api_name}. Available: {available}")
    
    return API_CONFIGS[api_name].copy()


def get_random_api_key(api_name: str) -> str:
    """
    Get a random API key for load balancing.
    
    Args:
        api_name: Name of the API
    
    Returns:
        Randomly selected API key
    """
    config = get_api_config(api_name)
    keys = config.get("keys", [])
    
    if not keys:
        raise ValueError(f"No API keys configured for {api_name}")
    
    return random.choice(keys)


def list_available_apis() -> list:
    """List all available API names."""
    return list(API_CONFIGS.keys())


def list_apis_by_type(api_type: str) -> list:
    """
    List APIs filtered by type.
    
    Args:
        api_type: Type of API ("image_generation" or "ocr")
    
    Returns:
        List of API names matching the type
    """
    return [
        name for name, config in API_CONFIGS.items()
        if config.get("type") == api_type
    ]


def get_default_ocr_api() -> str:
    """Get the default OCR API name."""
    return "gpt-5.2"


def check_api_configured(api_name: str) -> bool:
    """
    Check if an API is properly configured (not using placeholders).
    
    Args:
        api_name: Name of the API
    
    Returns:
        True if configured, False if using placeholder values
    """
    try:
        config = get_api_config(api_name)
        
        # Check for placeholder values
        placeholder_indicators = [
            "YOUR_",
            "PLACEHOLDER",
            "TODO:",
        ]
        
        for key, value in config.items():
            if isinstance(value, str):
                for indicator in placeholder_indicators:
                    if indicator in value.upper():
                        return False
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str):
                        for indicator in placeholder_indicators:
                            if indicator in item.upper():
                                return False
        
        return True
    except ValueError:
        return False


# =============================================================================
# BACKWARD COMPATIBILITY
# =============================================================================

# For backward compatibility with old scripts
def get_seedream_config(version: str = "4.0") -> Dict[str, Any]:
    """Get Seedream configuration (backward compatible)."""
    api_name = f"seedream{version}"
    return get_api_config(api_name)


def get_gpt_config(model: str = "4o") -> Dict[str, Any]:
    """Get GPT configuration (backward compatible)."""
    api_name = f"gpt-{model}"
    return get_api_config(api_name)
