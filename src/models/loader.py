"""Load a SimPO-trained model as a HuggingFace text-generation pipeline.

This module handles model loading with the correct dtype and device placement.
The pipeline automatically loads the associated tokenizer and chat template.
"""

import logging
from typing import Optional

import torch
from transformers import pipeline as hf_pipeline
from transformers import Pipeline

logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_pipeline(
    model_id: str,
    torch_dtype: str = "bfloat16",
    device: str = "cuda",
) -> Pipeline:
    """Load a text-generation pipeline for a SimPO-trained model.

    Args:
        model_id: HuggingFace model ID or local path to the model.
        torch_dtype: Model precision. One of 'bfloat16', 'float16', 'float32'.
        device: Device to place the model on ('cuda', 'cpu', or 'auto').

    Returns:
        A HuggingFace text-generation Pipeline ready for inference.

    Raises:
        ValueError: If torch_dtype is not recognized.
    """
    if torch_dtype not in DTYPE_MAP:
        raise ValueError(
            f"Unsupported torch_dtype '{torch_dtype}'. "
            f"Choose from: {list(DTYPE_MAP.keys())}"
        )

    dtype = DTYPE_MAP[torch_dtype]
    logger.info("Loading model '%s' with dtype=%s on device='%s'", model_id, torch_dtype, device)

    generator = hf_pipeline(
        "text-generation",
        model=model_id,
        model_kwargs={"torch_dtype": dtype},
        device=device,
    )

    logger.info("Model loaded successfully")
    return generator
