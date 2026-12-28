#!/usr/bin/env python3
"""Renderiza um PLY em vistas isométricas com PyVista."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


DATASET_DIR = Path(__file__).resolve().parent
ISOMETRIC_ELEVATION = math.degrees(math.atan(1 / math.sqrt(2)))


REPO_ROOT = DATASET_DIR.parent
OPEN3D_METHODS = ("poisson", "ball_pivoting", "alpha_shape")
NORMAL_ORIENTATION_MODES = ("tangent", "camera")
OPEN3D_PYTHON_ENV_VAR = "PIXEL_SCENARIO_OPEN3D_PYTHON"

DEFAULT_THREADS = 4
DEFAULT_NORMAL_MAX_NN = 30
DEFAULT_NORMAL_ORIENT_K = 15
DEFAULT_POISSON_SCALE = 1.1

INSTALL_HINT = (
    "Crie o ambiente isolado na raiz do repositório (open3d-cpu 0.20.0):\n"
    "  uv venv --python 3.13 .venv\n"
    "  uv pip install --python .venv/bin/python 'open3d-cpu==0.20.0'\n"
    f"Ou informe um Python externo via --open3d-python / {OPEN3D_PYTHON_ENV_VAR}."
)


@dataclass(frozen=True)
class ReconstructionConfig:
    method: str = "ball_pivoting"
    open3d_python: str = ""
    open3d_voxel_size: float = 0.0
    normal_orientation: str = "tangent"
    poisson_depth: int = 8
    poisson_density_quantile: float = 0.02
    bpa_radii: tuple[float, ...] = ()
    alpha: float = 0.0
    camera_direction: tuple[float, float, float] | None = None


@dataclass
class ReconstructionResult:
    vertices: np.ndarray
    triangles: np.ndarray
    colors: np.ndarray
    stats: dict[str, Any]


def camera_direction_from_angles(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def parse_bpa_radii(value: str | Sequence[float] | None) -> tuple[float, ...]:
    if value is None:
        return ()
    tokens = value.strip().split(",") if isinstance(value, str) else list(value)
    if isinstance(value, str) and not value.strip():
        return ()
    radii: list[float] = []
    for raw in tokens:
        if isinstance(raw, str):
            raw = raw.strip()
            if not raw:
                raise ValueError("Raios BPA inválidos: remova vírgulas vazias (ex.: '0.18,0.30,0.48').")
        try:
            num = float(raw)
        except ValueError as exc:
            raise ValueError(f"Raio BPA inválido '{raw}': informe números positivos separados por vírgula.") from exc
        if not math.isfinite(num) or num <= 0:
            raise ValueError(f"Raio BPA inválido ({num}): deve ser finito e > 0.")
        radii.append(num)
    return tuple(radii)


def resolve_open3d_python(open3d_python: str = "") -> str:
    """Resolve explicit Python, env var, or project-root .venv (keeping symlink path)."""
    explicit = (open3d_python or "").strip() or os.environ.get(OPEN3D_PYTHON_ENV_VAR, "").strip()
    if explicit:
        candidate = Path(explicit).expanduser()
        if not candidate.is_file():
            raise RuntimeError(f"Python Open3D não encontrado: {candidate}.\n{INSTALL_HINT}")
        return os.path.abspath(str(candidate))

    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
        candidate = REPO_ROOT / rel
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return os.path.abspath(str(candidate))

    raise RuntimeError(f"Ambiente isolado .venv não encontrado em {REPO_ROOT}.\n{INSTALL_HINT}")


def validate_config(config: ReconstructionConfig) -> None:
    if config.method not in OPEN3D_METHODS:
        raise ValueError(f"Método inválido '{config.method}'. Use: {', '.join(OPEN3D_METHODS)}.")
    if not math.isfinite(config.open3d_voxel_size) or config.open3d_voxel_size < 0:
        raise ValueError("open3d_voxel_size deve ser finito e >= 0.")
    if config.normal_orientation not in NORMAL_ORIENTATION_MODES:
        raise ValueError(f"normal_orientation inválido '{config.normal_orientation}'. Use: tangent ou camera.")
    if not isinstance(config.poisson_depth, int) or not (1 <= config.poisson_depth <= 14):
        raise ValueError("poisson_depth deve ser inteiro entre 1 e 14.")
    if not math.isfinite(config.poisson_density_quantile) or not (0.0 <= config.poisson_density_quantile < 1.0):
        raise ValueError("poisson_density_quantile deve estar em [0.0, 1.0).")
    parse_bpa_radii(config.bpa_radii)
    if not math.isfinite(config.alpha) or config.alpha < 0:
        raise ValueError("alpha deve ser finito e >= 0 (0 = automático).")
    if config.open3d_python and not Path(config.open3d_python).expanduser().is_file():
        raise ValueError(f"Python Open3D não encontrado: {config.open3d_python}.\n{INSTALL_HINT}")


def _prepare_normals(o3d: Any, pcd: Any, pts: np.ndarray, median_nn: float, config: ReconstructionConfig, warnings: list[str]) -> str:
    n_pts = len(pts)
    max_nn = min(DEFAULT_NORMAL_MAX_NN, n_pts - 1)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=max(median_nn * 3.5, 1e-5), max_nn=max_nn))
    normals = np.asarray(pcd.normals, dtype=np.float64)
    if len(normals) != n_pts or not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) < 1e-8):
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=max_nn))
        warnings.append("Normais recalculadas via KNN para pontos isolados.")
    pcd.normalize_normals()

    centroid = pts.mean(axis=0)
    cam_dir = np.asarray(config.camera_direction or camera_direction_from_angles(45.0, 35.26438968), dtype=np.float64)
    cam_dir /= float(np.linalg.norm(cam_dir))
    cam_pos = centroid + cam_dir * max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), median_nn, 1e-3) * 3.0

    orientation = config.normal_orientation
    if orientation == "tangent":
        try:
            pcd.orient_normals_consistent_tangent_plane(k=min(DEFAULT_NORMAL_ORIENT_K, max(3, n_pts - 1)))
            oriented = np.asarray(pcd.normals, dtype=np.float64)
            if float(np.mean(np.einsum("ij,ij->i", oriented, pts - centroid))) < 0.0:
                pcd.normals = o3d.utility.Vector3dVector(-oriented)
        except RuntimeError as exc:
            warnings.append(f"Orientação por plano tangente falhou ({exc}); fallback para 'camera'.")
            orientation = "camera"
    if orientation == "camera":
        pcd.orient_normals_towards_camera_location(cam_pos)
    return orientation


def _ensure_vertex_colors(o3d: Any, mesh: Any, pcd: Any) -> tuple[np.ndarray, bool]:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if mesh.has_vertex_colors():
        cols = np.asarray(mesh.vertex_colors, dtype=np.float64)
        if cols.shape == (len(verts), 3) and np.isfinite(cols).all():
            return np.clip(cols, 0.0, 1.0).astype(np.float32), False

    src_cols = np.asarray(pcd.colors, dtype=np.float64)
    tree = o3d.geometry.KDTreeFlann(pcd)
    transferred = np.empty((len(verts), 3), dtype=np.float64)
    for i, v in enumerate(verts):
        found, idx, _ = tree.search_knn_vector_3d(v, 1)
        transferred[i] = src_cols[idx[0]] if found > 0 else (0.5, 0.5, 0.5)
    return np.clip(transferred, 0.0, 1.0).astype(np.float32), True


def _reconstruct_open3d(points: np.ndarray, colors: np.ndarray, config: ReconstructionConfig) -> ReconstructionResult:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(f"Módulo 'open3d' indisponível em {sys.executable}: {exc}.\n{INSTALL_HINT}") from exc

    pts = np.asarray(points, dtype=np.float64)
    cols = np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
    if len(pts) < 4 or not np.isfinite(pts).all() or not np.isfinite(cols).all():
        raise ValueError(f"Nuvem inválida para '{config.method}': exige >= 4 pontos com XYZ/RGB finitos.")

    uniq_pts, inv, counts = np.unique(pts, axis=0, return_inverse=True, return_counts=True)
    if len(uniq_pts) < len(pts):
        mean_cols = np.zeros((len(uniq_pts), 3), dtype=np.float64)
        np.add.at(mean_cols, inv, cols)
        pts, cols = uniq_pts, mean_cols / counts[:, None]
    if len(pts) < 4:
        raise ValueError(f"Restaram apenas {len(pts)} pontos únicos (mínimo 4 para '{config.method}').")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    if config.open3d_voxel_size > 0.0:
        pcd = pcd.voxel_down_sample(voxel_size=float(config.open3d_voxel_size))
        if len(pcd.points) < 4:
            raise ValueError(f"Downsample ({config.open3d_voxel_size}) deixou {len(pcd.points)} pontos (mínimo 4).")

    proc_pts = np.asarray(pcd.points, dtype=np.float64)
    dists = np.asarray(pcd.compute_nearest_neighbor_distance(), dtype=np.float64)
    pos_dists = dists[dists > 0.0]
    if len(pos_dists) == 0:
        raise ValueError("Todos os pontos têm distância zero ao vizinho mais próximo.")
    median_nn = float(np.median(pos_dists))

    warnings: list[str] = []
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        if config.method in ("poisson", "ball_pivoting"):
            _prepare_normals(o3d, pcd, proc_pts, median_nn, config, warnings)

        if config.method == "poisson":
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=int(config.poisson_depth), scale=DEFAULT_POISSON_SCALE, n_threads=DEFAULT_THREADS
            )
            dens = np.asarray(densities, dtype=np.float64)
            if config.poisson_density_quantile > 0.0 and len(dens) == len(mesh.vertices):
                mask = dens < float(np.quantile(dens, config.poisson_density_quantile))
                if 0 < int(mask.sum()) < len(mesh.vertices):
                    mesh.remove_vertices_by_mask(mask)
        elif config.method == "ball_pivoting":
            radii = list(config.bpa_radii) if config.bpa_radii else [median_nn * f for f in (1.5, 2.5, 4.0)]
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, o3d.utility.DoubleVector(radii))
        elif config.method == "alpha_shape":
            eff_alpha = float(config.alpha) if config.alpha > 0.0 else median_nn * 3.0
            try:
                mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, eff_alpha)
            except RuntimeError as exc:
                raise ValueError(f"Alpha Shapes falhou (alpha={eff_alpha:.5g}, mediano={median_nn:.5g}): {exc}.") from exc
        else:
            raise ValueError(f"Método Open3D desconhecido: {config.method}")

        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        triangles = np.asarray(mesh.triangles, dtype=np.int32)
        if len(vertices) == 0 or len(triangles) == 0:
            raise ValueError(
                f"Open3D ({config.method}) gerou malha vazia (espaçamento mediano: {median_nn:.5g}). "
                "Ajuste raios BPA, alpha ou profundidade/corte de densidade."
            )
        vertex_colors, transferred = _ensure_vertex_colors(o3d, mesh, pcd)

    stats = {
        "method": config.method,
        "open3d_version": getattr(o3d, "__version__", "unknown"),
        "processed_points": int(len(proc_pts)),
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(triangles)),
        "median_nn_distance": median_nn,
        "colors_transferred": bool(transferred),
        "warnings": warnings,
    }
    return ReconstructionResult(vertices=vertices, triangles=triangles, colors=vertex_colors, stats=stats)


def reconstruct_surface_mesh(points: np.ndarray, colors: np.ndarray, config: ReconstructionConfig) -> ReconstructionResult:
    """Run Open3D surface reconstruction in an isolated external Python subprocess."""
    validate_config(config)
    python_exe = resolve_open3d_python(config.open3d_python)
    with tempfile.TemporaryDirectory(prefix="pixel_scenario_o3d_") as tmp_dir:
        tmp = Path(tmp_dir)
        in_npz, cfg_json, out_npz, meta_json = tmp / "in.npz", tmp / "cfg.json", tmp / "out.npz", tmp / "meta.json"
        np.savez(in_npz, points=np.asarray(points, dtype=np.float64), colors=np.asarray(colors, dtype=np.float64))
        cfg_dict = dataclasses.asdict(config)
        cfg_dict["open3d_python"] = ""
        cfg_json.write_text(json.dumps(cfg_dict), encoding="utf-8")

        env = os.environ.copy()
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[var] = str(DEFAULT_THREADS)

        cmd = [python_exe, str(Path(__file__).resolve()), "--worker", str(in_npz), str(cfg_json), str(out_npz), str(meta_json)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            err = ""
            if meta_json.is_file():
                try:
                    err = str(json.loads(meta_json.read_text(encoding="utf-8")).get("error", "")).strip()
                except Exception:
                    err = ""
            err = err or (proc.stderr or proc.stdout or "erro desconhecido").strip()
            hint = f"\n{INSTALL_HINT}" if "No module named" in err else ""
            raise RuntimeError(f"Falha no worker Open3D ({python_exe}, exit={proc.returncode}): {err}{hint}")

        with np.load(out_npz) as data:
            vertices = np.array(data["vertices"], dtype=np.float32, copy=True)
            triangles = np.array(data["triangles"], dtype=np.int32, copy=True)
            vertex_colors = np.array(data["colors"], dtype=np.float32, copy=True)
        stats = json.loads(meta_json.read_text(encoding="utf-8"))
        stats["open3d_python"] = python_exe
        return ReconstructionResult(vertices=vertices, triangles=triangles, colors=vertex_colors, stats=stats)


def _run_worker(argv: Sequence[str]) -> int:
    if len(argv) != 4:
        print("Uso interno: render_isometric_pyvista.py --worker in.npz cfg.json out.npz meta.json", file=sys.stderr)
        return 2
    in_npz, cfg_json, out_npz, meta_json = (Path(a) for a in argv)
    try:
        raw = json.loads(cfg_json.read_text(encoding="utf-8"))
        raw["bpa_radii"] = tuple(raw.get("bpa_radii") or ())
        cam = raw.get("camera_direction")
        raw["camera_direction"] = tuple(cam) if cam is not None else None
        config = ReconstructionConfig(**raw)
        with np.load(in_npz) as data:
            pts = np.array(data["points"], dtype=np.float64, copy=True)
            cols = np.array(data["colors"], dtype=np.float64, copy=True)
        result = _reconstruct_open3d(pts, cols, config)
        np.savez(out_npz, vertices=result.vertices, triangles=result.triangles, colors=result.colors)
        meta_json.write_text(json.dumps(result.stats), encoding="utf-8")
        return 0
    except Exception as exc:
        try:
            meta_json.write_text(json.dumps({"error": str(exc)}), encoding="utf-8")
        except Exception:
            pass
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, default=DATASET_DIR / "raw/rosedown_house.ply",
                        help="arquivo PLY individual")
    inputs.add_argument("--input-dir", type=Path,
                        help="pasta de entrada, incluindo PLYs de todas as subpastas")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR.parent / "results/Resultado_1",
                        help="pasta do resultado")
    parser.add_argument("--angles", type=int, nargs="+", default=[0, 90, 180, 360],
                        help="rotações em graus relativas ao azimute inicial")
    parser.add_argument("--azimuth", type=float, default=45.0, help="azimute inicial em graus")
    parser.add_argument("--elevation", type=float, default=ISOMETRIC_ELEVATION,
                        help="elevação da câmera em graus")
    parser.add_argument("--resolution", type=int, default=512, help="largura e altura do PNG")
    parser.add_argument("--point-size", type=float, default=4.0, help="tamanho dos pontos em pixels")
    parser.add_argument("--margin", type=float, default=1.10, help="multiplicador do enquadramento")
    parser.add_argument("--mode", choices=("points", "pixel-art", "voxel", "mesh"),
                        default="points", help="modo de renderização")
    parser.add_argument("--cutaway", action="store_true",
                        help="recorta o teto e as paredes externas voltadas à câmera (points e pixel-art)")
    parser.add_argument("--pixel-resolution", type=int, default=64,
                        help="resolução interna do modo pixel-art")
    parser.add_argument("--palette-size", type=int, default=32,
                        help="máximo de cores visíveis no modo pixel-art")
    parser.add_argument("--voxel-size", type=float,
                        help="aresta do voxel em unidades do PLY; padrão: extensão máxima / 64")
    parser.add_argument("--mesh-method", choices=OPEN3D_METHODS, default="ball_pivoting",
                        help="método de reconstrução Open3D")
    parser.add_argument("--mesh-voxel-size", type=float, default=0.0,
                        help="aresta para redução da nuvem antes de reconstruir (0 desativa)")
    parser.add_argument("--open3d-python", default="", help="interpretador com Open3D")
    args = parser.parse_args()
    if args.input_dir is not None:
        if not args.input_dir.is_dir():
            parser.error(f"pasta de entrada inválida ou inexistente: {args.input_dir}")
    elif args.input.suffix.lower() != ".ply" or not args.input.is_file():
        parser.error(f"arquivo PLY inválido ou inexistente: {args.input}")
    if not math.isfinite(args.azimuth) or not -90 < args.elevation < 90:
        parser.error("use azimute finito e elevação entre -90° e 90°")
    if args.resolution < 2:
        parser.error("a resolução deve ser pelo menos 2")
    if args.cutaway and args.mode not in ("points", "pixel-art"):
        parser.error("--cutaway requer --mode points ou pixel-art")
    if args.mode in ("points", "pixel-art") and not 0 < args.point_size < args.resolution:
        parser.error("use tamanho de ponto positivo e menor que a resolução")
    if not math.isfinite(args.margin) or args.margin < 1:
        parser.error("a margem deve ser finita e maior ou igual a 1")
    if args.mode == "pixel-art" and not 2 <= args.pixel_resolution <= args.resolution:
        parser.error("a resolução interna deve estar entre 2 e a resolução de saída")
    if not 1 <= args.palette_size <= 256:
        parser.error("a paleta deve conter entre 1 e 256 cores")
    if args.voxel_size is not None and (
        not math.isfinite(args.voxel_size) or args.voxel_size <= 0
    ):
        parser.error("a aresta do voxel deve ser finita e positiva")
    if not math.isfinite(args.mesh_voxel_size) or args.mesh_voxel_size < 0:
        parser.error("a aresta para redução da nuvem deve ser finita e não negativa")
    return args


def build_geometry(source, args):
    import pyvista as pv

    if args.mode in ("voxel", "mesh"):
        colors = next((source.point_data[name][:, :3] for name in ("RGB", "RGBA")
                       if name in source.point_data), None)
        if colors is None:
            colors = np.full((source.n_points, 3), 255, dtype=np.uint8)

        if args.mode == "mesh":
            result = reconstruct_surface_mesh(source.points, colors / 255, ReconstructionConfig(
                method=args.mesh_method,
                open3d_python=args.open3d_python,
                open3d_voxel_size=args.mesh_voxel_size,
            ))
            mesh = pv.PolyData.from_regular_faces(result.vertices, result.triangles)
            mesh.point_data["RGB"] = np.rint(result.colors * 255).astype(np.uint8)
            return mesh, {"scalars": "RGB", "rgb": True, "lighting": True}

        points = source.points.astype(np.float64)
        origin = points.min(axis=0)
        size = args.voxel_size or (np.ptp(points, axis=0).max() / 64 or 1.0)
        grid = np.floor((points - origin) / size)
        cells, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
        centers = pv.PolyData(origin + (cells + 0.5) * size)
        sums = np.zeros((len(cells), 3))
        np.add.at(sums, inverse, colors)
        centers.point_data["RGB"] = np.rint(sums / counts[:, None]).astype(np.uint8)
        cube = pv.Cube(x_length=size, y_length=size, z_length=size)
        mesh = centers.glyph(geom=cube, orient=False, scale=False)
        return mesh, {"scalars": "RGB", "rgb": True, "lighting": True}

    # Cria células de vértice inclusive para PLYs que contêm apenas coordenadas.
    cloud = pv.PolyData(source.points)
    color_options = {"color": "white"}
    for name in ("RGB", "RGBA"):
        if name in source.point_data:
            cloud.point_data[name] = source.point_data[name]
            color_options = {"scalars": name, "rgb": True}
            break
    return cloud, {
        **color_options, "style": "points", "render_points_as_spheres": False, "lighting": False
    }


def detect_cutaway(points):
    """Estimate the floor, ceiling and outer wall planes of a Z-up interior."""
    sample = points[::max(1, math.ceil(len(points) / 40_000))]
    floor, ceiling = np.quantile(sample[:, 2], [0.005, 0.995])
    height = ceiling - floor
    if height <= 0:
        raise ValueError("--cutaway requer uma nuvem de interior com extensão em Z")
    # Ignore the dense floor and ceiling when looking for vertical planes.
    z = sample[:, 2]
    walls = sample[(z > floor + 0.35 * height) & (z < floor + 0.85 * height), :2]
    if len(walls) < 16:
        raise ValueError("--cutaway requer pontos entre o piso e o teto para detectar paredes")

    span = np.ptp(np.quantile(walls, [0.01, 0.99], axis=0), axis=0).max()
    if span <= 0:
        raise ValueError("--cutaway requer paredes distribuídas no plano XY")
    # Test horizontal orientations, weighting alignments with concentrated wall points.
    best_score = -1
    for angle in np.arange(0, 90, 1):
        theta = math.radians(angle)
        cosine, sine = math.cos(theta), math.sin(theta)
        axes = np.array([[cosine, -sine], [sine, cosine]])
        projected = (walls @ axes).T
        histograms = []
        for coords in projected:
            low, high = np.quantile(coords, [0.005, 0.995])
            if high == low:
                histograms.append((np.array([len(coords)]), np.array([low, high])))
            else:
                histograms.append(np.histogram(coords, bins=100, range=(low, high)))
        score = sum(np.sum(counts.astype(float) ** 2) for counts, _ in histograms)
        if score > best_score:
            best_score, best_axes, best_histograms = score, axes, histograms

    planes = []
    for axis, (counts, edges) in zip(best_axes.T, best_histograms):
        centers = (edges[:-1] + edges[1:]) / 2
        band = max(1, len(counts) // 5)
        for sign, bins in ((-1, slice(0, band)), (1, slice(-band, None))):
            peak = counts[bins].argmax()
            if counts[bins][peak] >= 0.015 * len(walls):
                planes.append((sign * axis, sign * centers[bins][peak]))
    if not planes:
        raise ValueError("--cutaway não encontrou planos de parede externos")
    return floor + 0.02 * height, ceiling - 0.10 * height, 0.01 * span, planes


def cutaway_view(geometry, direction, cutaway):
    import pyvista as pv

    floor_limit, ceiling_limit, tolerance, planes = cutaway
    points = geometry.points
    z = points[:, 2]
    keep = z <= ceiling_limit
    for normal, offset in planes:
        if normal @ direction[:2] > 1e-6:
            keep &= (z <= floor_limit) | (points[:, :2] @ normal < offset - tolerance)
    if not keep.any():
        raise ValueError("--cutaway removeu todos os pontos desta vista")
    cloud = pv.PolyData(points[keep])
    for name in geometry.point_data:
        cloud.point_data[name] = geometry.point_data[name][keep]
    return cloud


def save_pixel_art(rgba, output, resolution, palette_size):
    from PIL import Image

    pixels = np.array(rgba)
    foreground = pixels[..., 3] > 0
    if foreground.any():
        rgb = Image.fromarray(pixels[foreground, :3][None, ...])
        indexed = rgb.quantize(colors=palette_size, dither=Image.Dither.NONE)
        pixels[foreground, :3] = np.asarray(indexed.convert("RGB"))[0]
    image = Image.fromarray(pixels)
    image.resize((resolution, resolution), Image.Resampling.NEAREST).save(output)


def render(args):
    from tqdm import tqdm

    with tqdm(total=3 + len(set(args.angles)), unit="etapa", dynamic_ncols=True) as progress:
        render_scene(args, progress)


def render_batch(args):
    from tqdm import tqdm

    inputs = sorted(path for path in args.input_dir.rglob("*")
                    if path.suffix.lower() == ".ply" and path.is_file())
    if not inputs:
        sys.exit(f"Nenhum PLY encontrado em {args.input_dir}")

    failures = 0
    with tqdm(inputs, desc="Cenas", unit="cena", dynamic_ncols=True) as scenes:
        for path in scenes:
            relative_path = path.relative_to(args.input_dir)
            scenes.set_postfix_str(str(relative_path))
            scene_args = argparse.Namespace(**vars(args))
            scene_args.input = path
            scene_args.output_dir = args.output_dir / relative_path.parent
            try:
                render(scene_args)
            except (OSError, RuntimeError, ValueError) as error:
                scenes.write(f"Falha em {relative_path}: {error}", file=sys.stderr)
                failures += 1
    if failures:
        sys.exit(f"{failures} de {len(inputs)} cenas com erro.")


def render_scene(args, progress):
    progress.set_description("Lendo PLY")
    import pyvista as pv

    source = pv.read(args.input)
    if not source.n_points or not np.isfinite(source.points).all():
        raise ValueError("o PLY deve conter pontos com coordenadas finitas")
    progress.update()

    progress.set_description("Reconstruindo malha" if args.mode == "mesh" else "Preparando geometria")
    geometry, render_options = build_geometry(source, args)
    cutaway = detect_cutaway(geometry.points) if args.cutaway else None
    progress.update()

    progress.set_description("Calculando enquadramento")
    center = np.asarray(geometry.center)
    points = geometry.points.astype(np.float64) - center
    distance = max(2 * geometry.length, 1.0)
    world_up = np.array([0.0, 0.0, 1.0])
    directions = {}
    half_frame = 0.0
    for angle in args.angles:
        azimuth = (args.azimuth % 360 + angle % 360) % 360
        direction = np.asarray(camera_direction_from_angles(azimuth, args.elevation))
        directions[angle] = direction
        right = np.cross(world_up, direction)
        right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        half_frame = max(half_frame, np.abs(points @ right).max(), np.abs(points @ up).max())

    # Mantém a mesma escala em todas as vistas e reserva espaço para os pontos.
    pixel_art = args.mode == "pixel-art"
    render_size = args.pixel_resolution if pixel_art else args.resolution
    point_size = 0.0
    if args.mode in ("points", "pixel-art"):
        point_size = max(1.0, args.point_size * render_size / args.resolution) if pixel_art else args.point_size
        render_options["point_size"] = point_size
    scale = (half_frame or 1.0) * args.margin / (1 - point_size / render_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    progress.update()
    plotter = pv.Plotter(off_screen=True, window_size=(render_size, render_size))
    try:
        if cutaway is None:
            plotter.add_mesh(geometry, **render_options)
        if pixel_art:
            plotter.disable_anti_aliasing()
        for index, (angle, direction) in enumerate(directions.items()):
            progress.set_description(f"Renderizando {angle}°")
            if cutaway is not None:
                view = cutaway_view(geometry, direction, cutaway)
                plotter.add_mesh(view, name="interior", render=False, reset_camera=False, **render_options)
            plotter.camera_position = (center + distance * direction, center, world_up)
            plotter.enable_parallel_projection()
            plotter.camera.parallel_scale = scale
            plotter.renderer.reset_camera_clipping_range()
            if index == 0:
                plotter.show(auto_close=False)
            else:
                plotter.render()

            output = args.output_dir / f"{args.input.stem}_Angulo {angle}.png"
            if pixel_art:
                rgba = plotter.screenshot(transparent_background=True)
                save_pixel_art(rgba, output, args.resolution, args.palette_size)
            else:
                plotter.screenshot(output, transparent_background=True, return_img=False)
            progress.write(str(output))
            progress.update()
        progress.set_description("Concluído")
    finally:
        plotter.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.exit(_run_worker(sys.argv[2:]))
    args = parse_args()
    if args.input_dir is None:
        render(args)
    else:
        render_batch(args)
