"""Configurações compartilhadas do pipeline Pixel Scenario."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ISOMETRIC_ELEVATION_DEG = math.degrees(math.atan(1.0 / math.sqrt(2.0)))


@dataclass
class PipelineConfig:
    """Parâmetros de execução para as etapas do pipeline."""

    # Etapa 1 — Entrada de N imagens
    input_paths: list[Path] = field(default_factory=list)
    allow_mock_inputs: bool = True
    mock_input_count: int = 3
    mock_image_size: tuple[int, int] = (512, 512)

    # Etapa 2 — VGGT (stub/mock por padrão para nunca rodar na CPU/sem GPU local)
    vggt_mode: Literal["mock", "local_gpu"] = "mock"
    vggt_model_id: str = "facebook/VGGT-1B"
    vggt_conf_threshold: float = 0.5
    mock_ply_path: Path | None = None

    # Etapa 3 — Renderização isométrica usando `scripts/render_isometric_pyvista.py`
    scene_name: str = "scene"
    render_mode: Literal["points", "pixel-art", "voxel", "mesh"] = "points"
    render_angles: tuple[int, ...] = (0,)
    azimuth_deg: float = 45.0
    elevation_deg: float = ISOMETRIC_ELEVATION_DEG
    render_resolution: int = 512
    point_size: float = 4.0
    margin: float = 1.10
    cutaway: bool = False
    cutaway_wall_margin: float = 0.02
    cutaway_ceiling_cut: float = 0.12
    cutaway_keep_floating: bool = False
    pixel_resolution: int = 64
    palette_size: int = 32
    voxel_size: float | None = None
    mesh_method: Literal["poisson", "ball_pivoting", "alpha_shape"] = "ball_pivoting"
    mesh_voxel_size: float = 0.0
    open3d_python: str = ""
    output_dir: Path | None = None
