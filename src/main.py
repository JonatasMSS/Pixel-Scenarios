"""Ponto de entrada principal do pipeline Pixel Scenario."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Permite executar diretamente via `python src/main.py` além de `uv run src/main.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from context import DEFAULT_EDIT_PROMPT, PipelineConfig, PipelineContext, sanitize_mplbackend

sanitize_mplbackend()

from handlers import (
    DisplayImageHandler,
    ImageInputHandler,
    IsometricRenderHandler,
    QwenImageEditHandler,
    VGGTHandler,
)
from pipeline import BaseHandler, Pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa o pipeline completo Pixel Scenario."
    )
    parser.add_argument(
        "--images",
        nargs="*",
        type=Path,
        default=[],
        help="Caminhos de arquivos ou pasta com as N imagens de entrada.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Executa VGGT e Qwen em modo mock/stub (para testes sem GPU CUDA).",
    )
    parser.add_argument(
        "--mock-ply",
        type=Path,
        default=None,
        help="Arquivo .ply opcional para simular o retorno do VGGT em modo mock.",
    )
    parser.add_argument(
        "--source-axis",
        choices=("auto", "vggt_opencv", "y_up", "z_down", "z_up"),
        default="auto",
        help="Convenção de eixo vertical da Point Cloud de entrada antes da orientação Z-up.",
    )
    parser.add_argument(
        "--angles",
        nargs="+",
        type=int,
        default=[0],
        help="Ângulos isométricos (em graus) para renderizar a Point Cloud.",
    )
    parser.add_argument(
        "--mode",
        choices=("points", "pixel-art", "voxel", "mesh"),
        default="points",
        help="Modo de renderização do scripts/render_isometric_pyvista.py.",
    )
    parser.add_argument(
        "--cutaway",
        action="store_true",
        help="Ativa o recorte automático de teto e paredes voltadas à câmera.",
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
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help=(
            "Peso finetunado opcional (nome em src/models/weights/ ou caminho completo). "
            "Se omitido, usa o modelo base Qwen/Qwen-Image-2.1 normal do cache."
        ),
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_EDIT_PROMPT,
        help="Prompt de edição usado na etapa do Qwen Image.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Desabilita a abertura do visualizador de imagens na etapa final.",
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
        VGGTHandler,             # 2. VGGT (GPU por padrão; `--mock` sem GPU) -> Point Cloud Z-up
        IsometricRenderHandler,  # 3. Render isométrico (scripts/render_isometric_pyvista.py)
        QwenImageEditHandler,    # 4. Edição pixel art (Qwen 2.1 GPU por padrão; `--mock` sem GPU)
        DisplayImageHandler,     # 5. Salvamento opcional e exibição segura das imagens finais
    ]

    execution_mode = "mock" if args.mock else "local_gpu"
    configs = PipelineConfig(
        input_paths=list(args.images),
        allow_mock_inputs=args.mock,
        vggt_mode=execution_mode,
        mock_ply_path=args.mock_ply,
        point_cloud_source_axis=args.source_axis,
        render_mode=args.mode,
        render_angles=tuple(args.angles),
        render_resolution=args.resolution,
        cutaway=args.cutaway,
        output_dir=args.output_dir,
        qwen_mode=execution_mode,
        finetuned_weights=args.weights,
        display_images=not args.no_display,
    )

    # Objeto comum que trafega entre os handlers (alguns atributos iniciam em None)
    context = PipelineContext(
        point_cloud=None,
        input_images=None,
        configs=configs,
        edit_prompt=args.prompt,
        output_images=None,
    )

    runner = Pipeline(pipeline)
    context = runner.run(context)

    resolved_weights = configs.resolve_finetuned_weights()
    logging.getLogger(__name__).info(
        "Pipeline finalizado | input_images=%d | point_cloud=%d pts | qwen_weights=%s | output_images=%d",
        len(context.input_images or []),
        context.point_cloud.n_points if context.point_cloud is not None else 0,
        resolved_weights if resolved_weights is not None else f"base ({configs.qwen_model_id})",
        len(context.output_images or []),
    )
    return context


if __name__ == "__main__":
    main()
