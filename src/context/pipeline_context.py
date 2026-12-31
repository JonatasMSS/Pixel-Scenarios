"""Objeto comum (Contexto) compartilhado entre todos os handlers do pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from context.config import PipelineConfig

if TYPE_CHECKING:
    import pyvista as pv
    from PIL import Image


@dataclass
class PipelineContext:
    """Estado compartilhado que trafega sequencialmente pelas etapas do pipeline.

    Atributos podem iniciar como ``None`` e são preenchidos progressivamente
    pelos handlers ao longo da cadeia.
    """

    point_cloud: pv.PolyData | None = None
    input_images: list[Image.Image] | None = None
    configs: PipelineConfig | None = None
    edit_prompt: str | None = None
    output_images: list[Image.Image] | None = None
