"""Etapa 2: Reconstrução 3D com VGGT (stub/mock seguro por padrão sem GPU local)."""

from __future__ import annotations

import importlib.util
import logging
import tempfile
from pathlib import Path

import numpy as np
import pyvista as pv

from context.config import PipelineConfig
from context.pipeline_context import PipelineContext
from pipeline.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class VGGTHandler(BaseHandler):
    """Recebe as N imagens do contexto e gera a Point Cloud (`pv.PolyData`).

    Por padrão opera em modo `mock` para evitar execução pesada sem GPU local.
    O pacote `vggt` já está instalado e integrado no método `_run_vggt_gpu`
    com trava explícita de segurança exigindo CUDA.
    """

    def run(self, context: PipelineContext) -> PipelineContext:
        if not context.input_images:
            raise ValueError("VGGTHandler requer `context.input_images` preenchido pela etapa anterior.")

        if context.configs is None:
            context.configs = PipelineConfig()
        cfg = context.configs

        vggt_installed = importlib.util.find_spec("vggt") is not None
        logger.info(
            "Pacote `vggt` instalado=%s | modo configurado='%s' | N=%d imagem(ns).",
            vggt_installed,
            cfg.vggt_mode,
            len(context.input_images),
        )

        if cfg.vggt_mode == "mock":
            context.point_cloud = self._build_mock_point_cloud(cfg.mock_ply_path)
            logger.info(
                "Etapa 2 (VGGT stub/mock) concluída sem usar GPU local: %d pontos gerados.",
                context.point_cloud.n_points,
            )
            return context

        if cfg.vggt_mode == "local_gpu":
            context.point_cloud = self._run_vggt_gpu(context, cfg)
            logger.info(
                "Etapa 2 (VGGT GPU) concluída: %d pontos reconstruídos.",
                context.point_cloud.n_points,
            )
            return context

        raise ValueError(f"Modo VGGT desconhecido: {cfg.vggt_mode!r}")

    @staticmethod
    def _build_mock_point_cloud(mock_ply_path: Path | None) -> pv.PolyData:
        """Carrega um `.ply` existente ou sintetiza um ambiente 3D leve em memória."""
        if mock_ply_path is not None:
            ply_path = Path(mock_ply_path)
            if not ply_path.is_file():
                raise FileNotFoundError(f"Arquivo mock PLY não encontrado: {ply_path}")
            cloud = pv.read(ply_path)
            if not isinstance(cloud, pv.PolyData):
                cloud = pv.PolyData(np.asarray(cloud.points, dtype=np.float32))
            return cloud

        # Gera uma pequena cena sintética (canto de sala com piso, 2 paredes, sofá e mesa)
        rng = np.random.default_rng(42)
        parts_xyz: list[np.ndarray] = []
        parts_rgb: list[np.ndarray] = []

        def add_box(
            bounds: tuple[float, float, float, float, float, float],
            color: tuple[int, int, int],
            n_pts: int,
        ) -> None:
            x0, x1, y0, y1, z0, z1 = bounds
            pts = rng.uniform([x0, y0, z0], [x1, y1, z1], size=(n_pts, 3)).astype(np.float32)
            jitter = rng.integers(-8, 9, size=(n_pts, 3))
            rgb = np.clip(np.array(color, dtype=np.int16) + jitter, 0, 255).astype(np.uint8)
            parts_xyz.append(pts)
            parts_rgb.append(rgb)

        # Piso e duas paredes em corte isométrico (Z-up)
        add_box((0.0, 4.0, 0.0, 4.0, 0.0, 0.05), (222, 198, 165), 8_000)   # Piso madeira clara
        add_box((0.0, 0.08, 0.0, 4.0, 0.05, 2.4), (242, 235, 220), 6_000)  # Parede esquerda
        add_box((0.0, 4.0, 3.92, 4.0, 0.05, 2.4), (232, 225, 210), 6_000)  # Parede fundo
        # Tapete, sofá, mesa de centro e planta
        add_box((1.0, 3.2, 1.0, 2.8, 0.05, 0.08), (196, 94, 70), 3_000)    # Tapete terracota
        add_box((1.1, 3.1, 2.8, 3.6, 0.05, 0.55), (46, 151, 155), 4_500)   # Assento sofá
        add_box((1.1, 3.1, 3.4, 3.65, 0.55, 0.95), (38, 132, 136), 2_500)  # Encosto sofá
        add_box((1.6, 2.6, 1.6, 2.2, 0.05, 0.42), (152, 99, 62), 2_500)    # Mesa de centro
        add_box((0.4, 0.85, 3.2, 3.65, 0.05, 0.45), (180, 140, 100), 1_200)  # Vaso
        add_box((0.35, 0.9, 3.15, 3.7, 0.45, 1.15), (79, 151, 83), 2_300)  # Folhagem

        points = np.vstack(parts_xyz)
        colors = np.vstack(parts_rgb)

        cloud = pv.PolyData(points)
        cloud.point_data["RGB"] = colors
        return cloud

    @staticmethod
    def _run_vggt_gpu(context: PipelineContext, cfg: PipelineConfig) -> pv.PolyData:
        """Integração com o pacote `vggt`, protegida contra execução sem GPU CUDA."""
        import torch
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Execução local do VGGT bloqueada: nenhuma GPU CUDA detectada. "
                "Mantenha `vggt_mode='mock'` localmente."
            )

        device = "cuda"
        major_cc, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major_cc >= 8 else torch.float16

        with tempfile.TemporaryDirectory(prefix="pixel_scenario_vggt_") as tmp_dir:
            image_paths: list[str] = []
            for idx, img in enumerate(context.input_images or []):
                p = Path(tmp_dir) / f"frame_{idx:04d}.png"
                img.save(p, format="PNG")
                image_paths.append(str(p))

            images_tensor = load_and_preprocess_images(image_paths).to(device)
            model = VGGT.from_pretrained(cfg.vggt_model_id).to(device)
            model.eval()

            with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
                predictions = model(images_tensor)

        world_pts = predictions["world_points"].squeeze(0).detach().cpu().float().numpy()
        conf = predictions["world_points_conf"].squeeze(0).detach().cpu().float().numpy()
        imgs = predictions["images"].squeeze(0).permute(0, 2, 3, 1).detach().cpu().float().numpy()

        mask = conf >= cfg.vggt_conf_threshold
        if not np.any(mask):
            mask = np.ones_like(conf, dtype=bool)

        xyz = world_pts[mask].reshape(-1, 3)
        rgb = np.clip(np.rint(imgs[mask].reshape(-1, 3) * 255.0), 0, 255).astype(np.uint8)

        cloud = pv.PolyData(xyz)
        cloud.point_data["RGB"] = rgb
        return cloud
