"""Configurações compartilhadas do pipeline Pixel Scenario."""

from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


def sanitize_mplbackend() -> None:
    """Troca MPLBACKEND='module://...' indisponível (ex.: Google Colab + uv) por 'Agg'."""
    backend = os.environ.get("MPLBACKEND", "").strip()
    if not backend.lower().startswith("module://"):
        return
    module_name = backend[len("module://"):].strip()
    try:
        available = bool(module_name) and importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        available = False
    if not available:
        os.environ["MPLBACKEND"] = "Agg"

ISOMETRIC_ELEVATION_DEG = math.degrees(math.atan(1.0 / math.sqrt(2.0)))

PointCloudSourceAxis = Literal["auto", "vggt_opencv", "y_up", "z_down", "z_up"]

SRC_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = SRC_DIR / "models"
DEFAULT_QWEN_CACHE_DIR = MODELS_DIR / "cache"
DEFAULT_QWEN_WEIGHTS_DIR = MODELS_DIR / "weights"

DEFAULT_EDIT_PROMPT = (
    "Transform the 3D isometric scene into a crisp 16-bit isometric pixel art diorama "
    "preserving exact layout, camera angle, furniture positions, color palette, and lighting, "
    "with clean solid surfaces and uniform square pixels."
)


@dataclass
class PipelineConfig:
    """Parâmetros de execução para as etapas do pipeline."""

    # Etapa 1 — Entrada de N imagens
    input_paths: list[Path] = field(default_factory=list)
    allow_mock_inputs: bool = False
    mock_input_count: int = 3
    mock_image_size: tuple[int, int] = (512, 512)

    # Etapa 2 — VGGT (GPU por padrão; use `--mock` para rodar sem GPU local)
    vggt_mode: Literal["mock", "local_gpu"] = "local_gpu"
    vggt_model_id: str = "facebook/VGGT-1B"
    vggt_conf_threshold: float = 0.5
    vggt_max_points: int | None = None
    mock_ply_path: Path | None = None
    point_cloud_source_axis: PointCloudSourceAxis = "auto"
    align_point_cloud_floor: bool = True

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

    # Etapa 4 — Qwen Image 2.1 (GPU por padrão; modelo base em cache; peso finetunado opcional)
    qwen_mode: Literal["mock", "local_gpu"] = "local_gpu"
    qwen_model_id: str = "Qwen/Qwen-Image-2.1"
    qwen_cache_dir: Path = DEFAULT_QWEN_CACHE_DIR
    qwen_weights_dir: Path = DEFAULT_QWEN_WEIGHTS_DIR
    finetuned_weights: Path | None = None
    qwen_negative_prompt: str = " "
    qwen_inference_steps: int = 25
    qwen_true_cfg_scale: float = 3.0

    # Etapa 5 — Salvamento e exibição das imagens finais
    display_images: bool = True

    def resolve_finetuned_weights(self) -> Path | None:
        """Resolve o caminho do peso finetunado quando informado; caso contrário retorna None."""
        if self.finetuned_weights is None or not str(self.finetuned_weights).strip():
            return None
        candidate = Path(self.finetuned_weights).expanduser()
        if candidate.is_absolute() or candidate.exists():
            return candidate
        return self.qwen_weights_dir.expanduser() / candidate
