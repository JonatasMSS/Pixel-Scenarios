"""Módulo de contexto e configurações do pipeline."""

from context.config import (
    DEFAULT_EDIT_PROMPT,
    DEFAULT_QWEN_CACHE_DIR,
    DEFAULT_QWEN_WEIGHTS_DIR,
    ISOMETRIC_ELEVATION_DEG,
    PipelineConfig,
    sanitize_mplbackend,
)
from context.pipeline_context import PipelineContext

__all__ = [
    "DEFAULT_EDIT_PROMPT",
    "DEFAULT_QWEN_CACHE_DIR",
    "DEFAULT_QWEN_WEIGHTS_DIR",
    "ISOMETRIC_ELEVATION_DEG",
    "PipelineConfig",
    "PipelineContext",
    "sanitize_mplbackend",
]
