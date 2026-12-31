"""Etapa 5: Salvamento opcional e exibição segura das imagens finais do pipeline."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from context.config import PipelineConfig
from context.pipeline_context import PipelineContext
from pipeline.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class DisplayImageHandler(BaseHandler):
    """Salva as imagens finais (se `output_dir` definido) e exibe se houver GUI disponível."""

    def run(self, context: PipelineContext) -> PipelineContext:
        if not context.output_images:
            raise ValueError(
                "DisplayImageHandler requer `context.output_images` preenchido pela etapa anterior."
            )

        if context.configs is None:
            context.configs = PipelineConfig()
        cfg = context.configs

        saved_paths: list[Path] = []
        if cfg.output_dir is not None:
            output_dir = Path(cfg.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            for idx, img in enumerate(context.output_images):
                out_path = output_dir / f"pixel_art_{idx:02d}.png"
                img.save(out_path, format="PNG")
                saved_paths.append(out_path)
            logger.info(
                "Etapa 5: %d imagem(ns) salva(s) em %s.",
                len(saved_paths),
                output_dir,
            )

        if cfg.display_images:
            if not self._has_graphical_environment():
                logger.warning(
                    "Etapa 5: ambiente gráfico indisponível (DISPLAY/WAYLAND_DISPLAY ausente); "
                    "exibição de imagens ignorada."
                )
            else:
                for idx, img in enumerate(context.output_images):
                    try:
                        img.show(title=f"Pixel Scenario {idx:02d}")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Etapa 5: falha ao exibir imagem %02d (%s); seguindo sem interromper.",
                            idx,
                            exc,
                        )
        else:
            logger.info("Etapa 5: exibição desabilitada (`display_images=False`).")

        return context

    @staticmethod
    def _has_graphical_environment() -> bool:
        """Verifica se há sessão gráfica disponível para abrir o visualizador de imagens."""
        if sys.platform.startswith("linux"):
            return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        return True
