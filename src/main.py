"""Ponto de entrada principal do pipeline Pixel Scenario."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Permite executar diretamente via `python src/main.py` além de `uv run`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from context import PipelineConfig, PipelineContext
from handlers import (
    ImageInputHandler,
    IsometricRenderHandler,
    VGGTHandler,
)
from pipeline import BaseHandler, Pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa as 3 primeiras etapas do pipeline Pixel Scenario."
    )
    parser.add_argument(
        "--images",
        nargs="*",
        type=Path,
        default=[],
        help="Caminhos de arquivos ou pasta com as N imagens de entrada.",
    )
    parser.add_argument(
        "--mock-ply",
        type=Path,
        default=None,
        help="Arquivo .ply opcional para simular o retorno do VGGT em modo mock.",
    )
    parser.add_argument(
        "--angles",
        nargs="+",
        type=int,
        default=[0],
        help="Ângulos isométricos (em graus) para renderizar a Point Cloud.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Resolução quadrada (NxN) das vistas isométricas geradas.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Pasta opcional para salvar as imagens isométricas renderizadas.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> PipelineContext:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    args = parse_args(argv)

    # Lista de classes (Handlers) do Chain of Responsibility modificado.
    # Sem `next_handler`: o executor percorre a lista chamando `.run(context)`.
    pipeline: list[type[BaseHandler]] = [
        ImageInputHandler,       # 1. Entrada de N imagens
        VGGTHandler,             # 2. VGGT (stub/mock seguro sem GPU local) -> Point Cloud
        IsometricRenderHandler,  # 3. Renderização isométrica (PyVista) pronta para o Qwen
        # Próximas etapas:
        # QwenImageEditHandler,
        # DisplayImageHandler,
    ]

    configs = PipelineConfig(
        input_paths=list(args.images),
        vggt_mode="mock",
        mock_ply_path=args.mock_ply,
        render_angles=tuple(args.angles),
        render_resolution=args.resolution,
        output_dir=args.output_dir,
    )

    # Objeto comum que trafega entre os handlers (alguns atributos iniciam em None)
    context = PipelineContext(
        point_cloud=None,
        input_images=None,
        configs=configs,
        edit_prompt=None,
        output_images=None,
    )

    runner = Pipeline(pipeline)
    context = runner.run(context)

    logging.getLogger(__name__).info(
        "Pipeline finalizado | input_images=%d | point_cloud=%d pts | edit_prompt=%r | output_images=%d",
        len(context.input_images or []),
        context.point_cloud.n_points if context.point_cloud is not None else 0,
        context.edit_prompt,
        len(context.output_images or []),
    )
    return context


if __name__ == "__main__":
    main()
