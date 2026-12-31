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
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Executa o pipeline completo Pixel Scenario.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Etapa 1 — Entrada e modo geral
    g_input = parser.add_argument_group("Etapa 1 — Entrada e modo geral")
    g_input.add_argument(
        "--images",
        nargs="*",
        type=Path,
        default=[],
        help="Caminhos de arquivos ou pasta com as N imagens de entrada.",
    )
    g_input.add_argument(
        "--mock",
        action="store_true",
        help="Atalho para executar VGGT e Qwen em modo mock/stub (sem GPU CUDA) e permitir entradas mock.",
    )
    g_input.add_argument(
        "--allow-mock-inputs",
        action="store_true",
        default=defaults.allow_mock_inputs,
        help="Permite gerar imagens mock quando --images não for informado.",
    )
    g_input.add_argument(
        "--mock-input-count",
        type=int,
        default=defaults.mock_input_count,
        help="Quantidade de imagens mock geradas quando allow_mock_inputs estiver ativo.",
    )
    g_input.add_argument(
        "--mock-image-size",
        nargs=2,
        type=int,
        metavar=("WIDTH", "HEIGHT"),
        default=list(defaults.mock_image_size),
        help="Largura e altura das imagens mock geradas.",
    )

    # Etapa 2 — VGGT e orientação da Point Cloud
    g_vggt = parser.add_argument_group("Etapa 2 — VGGT e orientação da Point Cloud")
    g_vggt.add_argument(
        "--vggt-mode",
        choices=("local_gpu", "mock"),
        default=None,
        help="Modo do VGGTHandler (sobrescreve --mock; padrão: local_gpu).",
    )
    g_vggt.add_argument(
        "--vggt-model-id",
        type=str,
        default=defaults.vggt_model_id,
        help="ID do modelo VGGT no Hugging Face Hub.",
    )
    g_vggt.add_argument(
        "--vggt-conf-threshold",
        type=float,
        default=defaults.vggt_conf_threshold,
        help="Limiar mínimo de confiança para filtrar pontos reconstruídos pelo VGGT.",
    )
    g_vggt.add_argument(
        "--max-points",
        type=int,
        default=defaults.vggt_max_points,
        help="Limite máximo de pontos mantidos na Point Cloud via amostragem uniforme (None = sem limite).",
    )
    g_vggt.add_argument(
        "--mock-ply",
        type=Path,
        default=defaults.mock_ply_path,
        help="Arquivo .ply opcional para simular o retorno do VGGT em modo mock.",
    )
    g_vggt.add_argument(
        "--source-axis",
        choices=("auto", "vggt_opencv", "y_up", "z_down", "z_up"),
        default=defaults.point_cloud_source_axis,
        help="Convenção de eixo vertical da Point Cloud de entrada antes da orientação Z-up.",
    )
    g_vggt.add_argument(
        "--no-align-floor",
        action="store_true",
        help="Desativa o alinhamento automático do piso em Z ≈ 0.",
    )

    # Etapa 3 — Renderização isométrica (PyVista) e Cutaway
    g_render = parser.add_argument_group("Etapa 3 — Renderização isométrica (PyVista) e Cutaway")
    g_render.add_argument(
        "--scene-name",
        type=str,
        default=defaults.scene_name,
        help="Nome base da cena para os arquivos renderizados (quando --mock-ply não for usado).",
    )
    g_render.add_argument(
        "--mode",
        choices=("points", "pixel-art", "voxel", "mesh"),
        default=defaults.render_mode,
        help="Modo de renderização do scripts/render_isometric_pyvista.py.",
    )
    g_render.add_argument(
        "--angles",
        nargs="+",
        type=int,
        default=list(defaults.render_angles),
        help="Ângulos isométricos (em graus) para renderizar a Point Cloud.",
    )
    g_render.add_argument(
        "--azimuth",
        type=float,
        default=defaults.azimuth_deg,
        help="Azimute inicial da câmera em graus.",
    )
    g_render.add_argument(
        "--elevation",
        type=float,
        default=defaults.elevation_deg,
        help="Elevação da câmera em graus.",
    )
    g_render.add_argument(
        "--resolution",
        type=int,
        default=defaults.render_resolution,
        help="Resolução quadrada (NxN) das vistas isométricas geradas.",
    )
    g_render.add_argument(
        "--point-size",
        type=float,
        default=defaults.point_size,
        help="Tamanho dos pontos em pixels (modos points e pixel-art).",
    )
    g_render.add_argument(
        "--margin",
        type=float,
        default=defaults.margin,
        help="Multiplicador de margem do enquadramento ortográfico.",
    )
    g_render.add_argument(
        "--cutaway",
        action="store_true",
        default=defaults.cutaway,
        help="Ativa o recorte automático de teto e paredes voltadas à câmera.",
    )
    g_render.add_argument(
        "--cutaway-wall-margin",
        type=float,
        default=defaults.cutaway_wall_margin,
        help="Margem adicional para dentro da parede no --cutaway (fração do vão).",
    )
    g_render.add_argument(
        "--cutaway-ceiling-cut",
        type=float,
        default=defaults.cutaway_ceiling_cut,
        help="Fração da altura removida do topo/teto no --cutaway.",
    )
    g_render.add_argument(
        "--cutaway-keep-floating",
        action="store_true",
        default=defaults.cutaway_keep_floating,
        help="Mantém fragmentos desconexos flutuantes após o --cutaway.",
    )
    g_render.add_argument(
        "--pixel-resolution",
        type=int,
        default=defaults.pixel_resolution,
        help="Resolução interna do modo pixel-art.",
    )
    g_render.add_argument(
        "--palette-size",
        type=int,
        default=defaults.palette_size,
        help="Máximo de cores visíveis no modo pixel-art.",
    )
    g_render.add_argument(
        "--voxel-size",
        type=float,
        default=defaults.voxel_size,
        help="Aresta do voxel em unidades da Point Cloud (None = extensão máxima / 64).",
    )
    g_render.add_argument(
        "--mesh-method",
        choices=("poisson", "ball_pivoting", "alpha_shape"),
        default=defaults.mesh_method,
        help="Método de reconstrução de malha Open3D (modo mesh).",
    )
    g_render.add_argument(
        "--mesh-voxel-size",
        type=float,
        default=defaults.mesh_voxel_size,
        help="Aresta para redução da nuvem antes da reconstrução Open3D (0 desativa).",
    )
    g_render.add_argument(
        "--open3d-python",
        type=str,
        default=defaults.open3d_python,
        help="Caminho para o interpretador Python com Open3D (modo mesh).",
    )

    # Etapa 4 — Qwen Image 2.1
    g_qwen = parser.add_argument_group("Etapa 4 — Qwen Image 2.1")
    g_qwen.add_argument(
        "--qwen-mode",
        choices=("local_gpu", "mock"),
        default=None,
        help="Modo do QwenImageEditHandler (sobrescreve --mock; padrão: local_gpu).",
    )
    g_qwen.add_argument(
        "--qwen-model-id",
        type=str,
        default=defaults.qwen_model_id,
        help="ID do modelo Qwen no Hugging Face Hub.",
    )
    g_qwen.add_argument(
        "--qwen-cache-dir",
        type=Path,
        default=defaults.qwen_cache_dir,
        help="Pasta de cache do Hugging Face Hub para o modelo base Qwen.",
    )
    g_qwen.add_argument(
        "--qwen-weights-dir",
        type=Path,
        default=defaults.qwen_weights_dir,
        help="Pasta base onde ficam os pesos finetunados (LoRA).",
    )
    g_qwen.add_argument(
        "--weights",
        type=Path,
        default=defaults.finetuned_weights,
        help=(
            "Peso finetunado opcional (nome em --qwen-weights-dir ou caminho completo). "
            "Se omitido, usa o modelo base do cache."
        ),
    )
    g_qwen.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_EDIT_PROMPT,
        help="Prompt de edição usado na etapa do Qwen Image.",
    )
    g_qwen.add_argument(
        "--negative-prompt",
        type=str,
        default=defaults.qwen_negative_prompt,
        help="Prompt negativo usado na inferência do Qwen Image.",
    )
    g_qwen.add_argument(
        "--inference-steps",
        type=int,
        default=defaults.qwen_inference_steps,
        help="Número de passos de inferência do Qwen Image.",
    )
    g_qwen.add_argument(
        "--true-cfg-scale",
        type=float,
        default=defaults.qwen_true_cfg_scale,
        help="Escala de CFG (true_cfg_scale) do Qwen Image.",
    )

    # Etapa 5 — Saída e exibição
    g_out = parser.add_argument_group("Etapa 5 — Saída e exibição")
    g_out.add_argument(
        "--output-dir",
        type=Path,
        default=defaults.output_dir,
        help="Pasta opcional para salvar as imagens renderizadas e finais.",
    )
    g_out.add_argument(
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
    defaults = PipelineConfig()

    # Lista de classes (Handlers) do Chain of Responsibility modificado.
    # Sem `next_handler`: o executor percorre a lista chamando `.run(context)`.
    pipeline: list[type[BaseHandler]] = [
        ImageInputHandler,       # 1. Entrada de N imagens
        VGGTHandler,             # 2. VGGT (GPU por padrão; `--mock` sem GPU) -> Point Cloud Z-up
        IsometricRenderHandler,  # 3. Render isométrico (scripts/render_isometric_pyvista.py)
        QwenImageEditHandler,    # 4. Edição pixel art (Qwen 2.1 GPU por padrão; `--mock` sem GPU)
        DisplayImageHandler,     # 5. Salvamento opcional e exibição segura das imagens finais
    ]

    vggt_mode = args.vggt_mode or ("mock" if args.mock else defaults.vggt_mode)
    qwen_mode = args.qwen_mode or ("mock" if args.mock else defaults.qwen_mode)
    allow_mock_inputs = args.allow_mock_inputs or args.mock

    configs = PipelineConfig(
        input_paths=list(args.images),
        allow_mock_inputs=allow_mock_inputs,
        mock_input_count=args.mock_input_count,
        mock_image_size=(args.mock_image_size[0], args.mock_image_size[1]),
        vggt_mode=vggt_mode,
        vggt_model_id=args.vggt_model_id,
        vggt_conf_threshold=args.vggt_conf_threshold,
        vggt_max_points=args.max_points,
        mock_ply_path=args.mock_ply,
        point_cloud_source_axis=args.source_axis,
        align_point_cloud_floor=not args.no_align_floor,
        scene_name=args.scene_name,
        render_mode=args.mode,
        render_angles=tuple(args.angles),
        azimuth_deg=args.azimuth,
        elevation_deg=args.elevation,
        render_resolution=args.resolution,
        point_size=args.point_size,
        margin=args.margin,
        cutaway=args.cutaway,
        cutaway_wall_margin=args.cutaway_wall_margin,
        cutaway_ceiling_cut=args.cutaway_ceiling_cut,
        cutaway_keep_floating=args.cutaway_keep_floating,
        pixel_resolution=args.pixel_resolution,
        palette_size=args.palette_size,
        voxel_size=args.voxel_size,
        mesh_method=args.mesh_method,
        mesh_voxel_size=args.mesh_voxel_size,
        open3d_python=args.open3d_python,
        output_dir=args.output_dir,
        qwen_mode=qwen_mode,
        qwen_model_id=args.qwen_model_id,
        qwen_cache_dir=args.qwen_cache_dir,
        qwen_weights_dir=args.qwen_weights_dir,
        finetuned_weights=args.weights,
        qwen_negative_prompt=args.negative_prompt,
        qwen_inference_steps=args.inference_steps,
        qwen_true_cfg_scale=args.true_cfg_scale,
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
