"""Etapa 2: Reconstrução 3D com VGGT (GPU CUDA por padrão; use `--mock` sem GPU)."""

from __future__ import annotations

import gc
import importlib.util
import logging
import tempfile
from pathlib import Path

import numpy as np

from context.config import PipelineConfig, PointCloudSourceAxis, sanitize_mplbackend
from context.pipeline_context import PipelineContext
from pipeline.base_handler import BaseHandler

sanitize_mplbackend()

import pyvista as pv  # noqa: E402

logger = logging.getLogger(__name__)

_STATIC_Z_UP_ROTATIONS: dict[str, np.ndarray] = {
    "vggt_opencv": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
    "y_up": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    "z_down": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
    "z_up": np.eye(3, dtype=np.float64),
    "auto": np.eye(3, dtype=np.float64),
}


def _z_up_rotation_from_extrinsics(camera_extrinsics: np.ndarray) -> np.ndarray:
    """Calcula rotação própria ortonormal (det=+1) levando a cena OpenCV para +Z para cima."""
    ext = np.asarray(camera_extrinsics, dtype=np.float64)
    if ext.ndim == 2:
        ext = ext[np.newaxis, ...]
    if ext.ndim != 3 or ext.shape[1] != 3 or ext.shape[2] not in (3, 4):
        raise ValueError(
            f"`camera_extrinsics` deve ter shape (S, 3, 4) ou (3, 4); recebido {ext.shape}."
        )
    if ext.shape[0] == 0:
        return _STATIC_Z_UP_ROTATIONS["vggt_opencv"]

    rot = ext[:, :3, :3]  # world -> camera (linha 0=right, 1=down, 2=forward)
    rot = rot[np.all(np.isfinite(rot), axis=(1, 2))]
    if rot.shape[0] == 0:
        return _STATIC_Z_UP_ROTATIONS["vggt_opencv"]

    up = np.mean(-rot[:, 1, :], axis=0)
    up_norm = np.linalg.norm(up)
    up = up / up_norm if up_norm > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)

    fwd = np.mean(rot[:, 2, :], axis=0)
    if np.linalg.norm(fwd) <= 1e-6:
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    y_axis = fwd - np.dot(fwd, up) * up
    y_norm = np.linalg.norm(y_axis)
    if y_norm > 1e-6:
        y_axis = y_axis / y_norm
        x_axis = np.cross(y_axis, up)
        x_axis = x_axis / np.linalg.norm(x_axis)
    else:
        right = np.mean(rot[:, 0, :], axis=0)
        x_axis = right - np.dot(right, up) * up
        if np.linalg.norm(x_axis) <= 1e-6:
            for fallback in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
                x_axis = fallback - np.dot(fallback, up) * up
                if np.linalg.norm(x_axis) > 1e-6:
                    break
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(up, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

    return np.vstack([x_axis, y_axis, up])


def orient_point_cloud_z_up(
    cloud: pv.PolyData,
    *,
    source_axis: PointCloudSourceAxis = "auto",
    camera_extrinsics: np.ndarray | None = None,
    align_floor_to_zero: bool = True,
) -> pv.PolyData:
    """Orienta uma Point Cloud para convenção right-handed +Z para cima (sem espelhar)."""
    if source_axis not in _STATIC_Z_UP_ROTATIONS:
        raise ValueError(f"Convenção `source_axis` desconhecida: {source_axis!r}")

    if cloud.n_points == 0:
        return cloud

    if camera_extrinsics is not None and source_axis in ("auto", "vggt_opencv"):
        r_align = _z_up_rotation_from_extrinsics(camera_extrinsics)
    else:
        r_align = _STATIC_Z_UP_ROTATIONS[source_axis]

    points = np.asarray(cloud.points, dtype=np.float64)
    points_zup = points @ r_align.T

    if align_floor_to_zero:
        finite_z = points_zup[np.isfinite(points_zup[:, 2]), 2]
        if finite_z.size > 0:
            points_zup[:, 2] -= float(np.quantile(finite_z, 0.01))

    oriented = pv.PolyData(points_zup.astype(np.float32))
    for name in cloud.point_data:
        oriented.point_data[name] = np.array(cloud.point_data[name], copy=True)
    return oriented


def downsample_point_cloud(
    cloud: pv.PolyData,
    max_points: int | None,
    *,
    seed: int = 42,
) -> pv.PolyData:
    """Limita a Point Cloud a no máximo `max_points` pontos via amostragem uniforme."""
    if max_points is None or max_points <= 0 or cloud.n_points <= max_points:
        return cloud

    rng = np.random.default_rng(seed)
    indices = rng.choice(cloud.n_points, size=max_points, replace=False)
    indices.sort()

    sampled = pv.PolyData(np.asarray(cloud.points, dtype=np.float32)[indices])
    for name in cloud.point_data:
        sampled.point_data[name] = np.array(cloud.point_data[name][indices], copy=True)
    return sampled


class VGGTHandler(BaseHandler):
    """Recebe as N imagens do contexto e gera a Point Cloud (`pv.PolyData`).

    Por padrão opera em modo `local_gpu` com trava explícita exigindo CUDA.
    Use `--mock` (`vggt_mode="mock"`) para testes locais sem GPU.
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
            cloud = self._build_mock_point_cloud(cfg.mock_ply_path)
            cloud = orient_point_cloud_z_up(
                cloud,
                source_axis=cfg.point_cloud_source_axis,
                align_floor_to_zero=cfg.align_point_cloud_floor,
            )
            context.point_cloud = downsample_point_cloud(cloud, cfg.vggt_max_points)
            logger.info(
                "Etapa 2 (VGGT stub/mock) concluída sem usar GPU local: %d pontos gerados (source_axis=%s).",
                context.point_cloud.n_points,
                cfg.point_cloud_source_axis,
            )
            return context

        if cfg.vggt_mode == "local_gpu":
            cloud = self._run_vggt_gpu(context, cfg)
            context.point_cloud = downsample_point_cloud(cloud, cfg.vggt_max_points)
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
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Execução local do VGGT bloqueada: nenhuma GPU CUDA detectada. "
                "Passe `--mock` para executar localmente sem GPU."
            )

        device = "cuda"
        major_cc, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major_cc >= 8 else torch.float16

        model = None
        images_tensor = None
        predictions = None
        pose_enc = None
        extrinsic = None
        try:
            with tempfile.TemporaryDirectory(prefix="pixel_scenario_vggt_") as tmp_dir:
                image_paths: list[str] = []
                for idx, img in enumerate(context.input_images or []):
                    p = Path(tmp_dir) / f"frame_{idx:04d}.png"
                    img.save(p, format="PNG")
                    image_paths.append(str(p))

                images_tensor = load_and_preprocess_images(image_paths).to(device)
                model = VGGT.from_pretrained(cfg.vggt_model_id).to(device)
                model.eval()

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                    predictions = model(images_tensor)

            world_pts = predictions["world_points"].squeeze(0).detach().cpu().float().numpy()
            conf = predictions["world_points_conf"].squeeze(0).detach().cpu().float().numpy()
            imgs = predictions["images"].squeeze(0).permute(0, 2, 3, 1).detach().cpu().float().numpy()

            pose_enc = predictions.get("pose_enc")
            camera_extrinsics: np.ndarray | None = None
            if pose_enc is not None:
                extrinsic, _ = pose_encoding_to_extri_intri(pose_enc, build_intrinsics=False)
                camera_extrinsics = extrinsic.squeeze(0).detach().cpu().float().numpy()
        finally:
            del model, images_tensor, predictions, pose_enc, extrinsic
            gc.collect()
            torch.cuda.empty_cache()

        mask = conf >= cfg.vggt_conf_threshold
        if not np.any(mask):
            mask = np.ones_like(conf, dtype=bool)

        xyz = world_pts[mask].reshape(-1, 3)
        rgb = np.clip(np.rint(imgs[mask].reshape(-1, 3) * 255.0), 0, 255).astype(np.uint8)

        cloud = pv.PolyData(xyz)
        cloud.point_data["RGB"] = rgb
        effective_source_axis: PointCloudSourceAxis = (
            "vggt_opencv" if cfg.point_cloud_source_axis == "auto" else cfg.point_cloud_source_axis
        )
        return orient_point_cloud_z_up(
            cloud,
            source_axis=effective_source_axis,
            camera_extrinsics=camera_extrinsics,
            align_floor_to_zero=cfg.align_point_cloud_floor,
        )
