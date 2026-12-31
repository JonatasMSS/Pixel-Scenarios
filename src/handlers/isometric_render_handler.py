"""Etapa 3: Renderização isométrica da Point Cloud usando `scripts/render_isometric_pyvista.py`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from context.config import PipelineConfig
from context.pipeline_context import PipelineContext
from pipeline.base_handler import BaseHandler

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_isometric_pyvista as pv_renderer  # noqa: E402

logger = logging.getLogger(__name__)


class IsometricRenderHandler(BaseHandler):
    """Renderiza `context.point_cloud` utilizando o script `scripts/render_isometric_pyvista.py`.

    As imagens isométricas resultantes são armazenadas em `context.output_images`
    (e opcionalmente salvas em `configs.output_dir`), prontas para a etapa do Qwen Image.
    """

    def run(self, context: PipelineContext) -> PipelineContext:
        if context.point_cloud is None:
            raise ValueError(
                "IsometricRenderHandler requer `context.point_cloud` preenchido pelo VGGTHandler."
            )

        if context.configs is None:
            context.configs = PipelineConfig()
        cfg = context.configs

        scene_name = (
            Path(cfg.mock_ply_path).stem
            if cfg.mock_ply_path is not None
            else cfg.scene_name
        )

        render_args = argparse.Namespace(
            angles=list(cfg.render_angles),
            azimuth=cfg.azimuth_deg,
            elevation=cfg.elevation_deg,
            resolution=cfg.render_resolution,
            point_size=cfg.point_size,
            margin=cfg.margin,
            mode=cfg.render_mode,
            cutaway=cfg.cutaway,
            cutaway_wall_margin=cfg.cutaway_wall_margin,
            cutaway_ceiling_cut=cfg.cutaway_ceiling_cut,
            cutaway_keep_floating=cfg.cutaway_keep_floating,
            pixel_resolution=cfg.pixel_resolution,
            palette_size=cfg.palette_size,
            voxel_size=cfg.voxel_size,
            mesh_method=cfg.mesh_method,
            mesh_voxel_size=cfg.mesh_voxel_size,
            open3d_python=cfg.open3d_python,
            output_dir=cfg.output_dir,
        )

        renders = pv_renderer.render_polydata(
            source=context.point_cloud,
            args=render_args,
            scene_name=scene_name,
        )
        context.output_images = renders

        logger.info(
            "Etapa 3 concluída via scripts/render_isometric_pyvista.py: %d vista(s) (%dx%d, modo=%s, cutaway=%s).",
            len(renders),
            cfg.render_resolution,
            cfg.render_resolution,
            cfg.render_mode,
            cfg.cutaway,
        )
        return context
