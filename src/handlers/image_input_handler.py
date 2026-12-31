"""Etapa 1: Entrada, carregamento e validação das N imagens."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image, ImageDraw

from context.config import PipelineConfig
from context.pipeline_context import PipelineContext
from pipeline.base_handler import BaseHandler

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class ImageInputHandler(BaseHandler):
    """Carrega e valida as N imagens de entrada no `PipelineContext`."""

    def run(self, context: PipelineContext) -> PipelineContext:
        if context.configs is None:
            context.configs = PipelineConfig()
        cfg = context.configs

        loaded_images: list[Image.Image] = []

        # 1. Caso `context.input_images` já tenha sido preenchido em memória
        if context.input_images:
            for item in context.input_images:
                if isinstance(item, Image.Image):
                    loaded_images.append(item.convert("RGB"))
                elif isinstance(item, (str, Path)):
                    loaded_images.extend(self._load_from_path(Path(item)))
                else:
                    raise TypeError(f"Tipo inválido em input_images: {type(item)!r}")

        # 2. Caso caminhos tenham sido passados em `configs.input_paths`
        elif cfg.input_paths:
            for raw_path in cfg.input_paths:
                loaded_images.extend(self._load_from_path(Path(raw_path)))

        # 3. Fallback mock para permitir testar a estrutura sem arquivos externos
        elif cfg.allow_mock_inputs:
            loaded_images = self._generate_mock_images(
                count=cfg.mock_input_count,
                size=cfg.mock_image_size,
            )
            logger.info(
                "Nenhuma imagem fornecida; %d imagens mock (%dx%d) geradas para teste.",
                len(loaded_images),
                cfg.mock_image_size[0],
                cfg.mock_image_size[1],
            )

        if not loaded_images:
            raise ValueError(
                "Nenhuma imagem de entrada encontrada. Informe `input_images` no contexto "
                "ou `configs.input_paths`."
            )

        context.input_images = loaded_images
        logger.info("Etapa 1 concluída: %d imagem(ns) pronta(s) no contexto.", len(loaded_images))
        return context

    @staticmethod
    def _load_from_path(path: Path) -> list[Image.Image]:
        if not path.exists():
            raise FileNotFoundError(f"Caminho de imagem não encontrado: {path}")

        if path.is_dir():
            files = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if not files:
                raise ValueError(f"Nenhuma imagem suportada encontrada na pasta: {path}")
            return [ImageInputHandler._open_rgb(f) for f in files]

        return [ImageInputHandler._open_rgb(path)]

    @staticmethod
    def _open_rgb(file_path: Path) -> Image.Image:
        with Image.open(file_path) as img:
            return img.convert("RGB")

    @staticmethod
    def _generate_mock_images(count: int, size: tuple[int, int]) -> list[Image.Image]:
        n = max(1, count)
        palettes = [
            ((228, 209, 178), (46, 151, 155)),
            ((234, 226, 213), (196, 94, 70)),
            ((223, 221, 239), (71, 112, 181)),
        ]
        images: list[Image.Image] = []
        for idx in range(n):
            bg, accent = palettes[idx % len(palettes)]
            img = Image.new("RGB", size, color=bg)
            draw = ImageDraw.Draw(img)
            w, h = size
            margin_x, margin_y = w // 5, h // 4
            draw.rectangle(
                [margin_x, margin_y, w - margin_x, h - margin_y],
                fill=accent,
                outline=(42, 45, 48),
                width=3,
            )
            images.append(img)
        return images
