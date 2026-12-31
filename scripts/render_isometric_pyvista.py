#!/usr/bin/env python3
"""Renderiza um PLY em vistas isométricas com PyVista."""

from __future__ import annotations

import argparse
from collections import deque
import dataclasses
import importlib.util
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


def _sanitize_mplbackend() -> None:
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


def _import_pyvista():
    _sanitize_mplbackend()
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
    import pyvista as pv

    pv.OFF_SCREEN = True
    return pv


_sanitize_mplbackend()


SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
ISOMETRIC_ELEVATION = math.degrees(math.atan(1 / math.sqrt(2)))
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
    parser.add_argument("--cutaway-wall-margin", type=float, default=0.02,
                        help="margem adicional para dentro da parede no --cutaway (fração do vão)")
    parser.add_argument("--cutaway-ceiling-cut", type=float, default=0.12,
                        help="fração da altura removida do topo no --cutaway")
    parser.add_argument("--cutaway-keep-floating", action="store_true",
                        help="mantém fragmentos desconexos flutuantes após o --cutaway")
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
    if not math.isfinite(args.cutaway_wall_margin) or not 0.0 <= args.cutaway_wall_margin < 0.5:
        parser.error("--cutaway-wall-margin deve estar em [0.0, 0.5)")
    if not math.isfinite(args.cutaway_ceiling_cut) or not 0.0 <= args.cutaway_ceiling_cut < 0.8:
        parser.error("--cutaway-ceiling-cut deve estar em [0.0, 0.8)")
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
    pv = _import_pyvista()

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


@dataclass(frozen=True)
class PlanarSegment:
    """Segmento planar extraído por RANSAC iterativo (Anagnostopoulos et al., 2016)."""

    normal: np.ndarray
    offset: float
    centroid: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    point_count: int
    voxel_count: int
    thickness: float
    inner_thickness: float
    outer_thickness: float
    density: float
    tangent: np.ndarray
    bitangent: np.ndarray
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    is_exterior: bool
    label: str = "other"


@dataclass(frozen=True)
class CutawayModel:
    """Modelo estrutural (piso, teto e paredes) detectado para o recorte --cutaway."""

    floor_z: float
    ceiling_z: float
    height: float
    span: float
    floor_limit: float
    ceiling_limit: float
    wall_margin: float
    dist_thresh: float
    room_center: np.ndarray
    ceiling_levels: tuple[float, ...]
    segments: tuple[PlanarSegment, ...]
    floors: tuple[PlanarSegment, ...]
    ceilings: tuple[PlanarSegment, ...]
    walls: tuple[PlanarSegment, ...]
    remove_floating: bool


def _grid_sort_order(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Ordena coordenadas inteiras 3D usando chaves empacotadas int64 quando seguro, ou lexsort."""
    dims = np.maximum(grid.max(axis=0) + 1, 1)
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < (1 << 62):
        keys = grid[:, 0] + dims[0] * (grid[:, 1] + dims[1] * grid[:, 2])
        order = np.argsort(keys)
        return order, keys[order]
    order = np.lexsort((grid[:, 2], grid[:, 1], grid[:, 0]))
    return order, None


def _voxelize_points(points: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Reduz a nuvem por centróides de voxel em NumPy puro, preservando contagem original."""
    origin = points.min(axis=0)
    grid = np.floor((points - origin) / voxel_size).astype(np.int64)
    order, sorted_keys = _grid_sort_order(grid)
    boundaries = np.empty(len(order), dtype=bool)
    boundaries[0] = True
    if sorted_keys is not None:
        boundaries[1:] = sorted_keys[1:] != sorted_keys[:-1]
    else:
        sorted_grid = grid[order]
        boundaries[1:] = np.any(sorted_grid[1:] != sorted_grid[:-1], axis=1)
    starts = np.flatnonzero(boundaries)
    counts = np.diff(np.append(starts, len(order)))
    vox_pts = np.add.reduceat(points[order], starts, axis=0) / counts[:, None]
    return vox_pts, counts


def _preprocess_cutaway_cloud(points: np.ndarray) -> dict[str, Any]:
    """Step 1 (Anagnostopoulos et al., 2016): validação, voxelização e alinhamento XY dominante."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 16:
        raise ValueError("--cutaway requer pelo menos 16 pontos para detectar estrutura")

    z_lo, z_hi = (float(v) for v in np.quantile(pts[:, 2], [0.005, 0.995]))
    raw_height = z_hi - z_lo
    if raw_height <= 0:
        raise ValueError("--cutaway requer uma nuvem de interior com extensão em Z")

    xy_bounds = np.quantile(pts[:, :2], [0.01, 0.99], axis=0)
    span = float(np.ptp(xy_bounds, axis=0).max())
    if span <= 0:
        raise ValueError("--cutaway requer paredes distribuídas no plano XY")

    voxel_size = max(span / 100.0, raw_height / 70.0, 1e-5)
    vox_pts, vox_counts = _voxelize_points(pts, voxel_size)
    if len(vox_pts) > 35_000:
        voxel_size *= math.sqrt(len(vox_pts) / 25_000.0)
        vox_pts, vox_counts = _voxelize_points(pts, voxel_size)

    # Estima a rotação XY dominante das paredes para projeções X-Z / Y-Z e métricas orientadas.
    wall_band = vox_pts[
        (vox_pts[:, 2] > z_lo + 0.25 * raw_height) & (vox_pts[:, 2] < z_lo + 0.85 * raw_height),
        :2,
    ]
    best_score = -1.0
    xy_rotation = np.eye(3, dtype=np.float64)
    if len(wall_band) >= 16:
        for deg in range(0, 90, 1):
            theta = math.radians(deg)
            c, s = math.cos(theta), math.sin(theta)
            rot2 = np.array([[c, -s], [s, c]], dtype=np.float64)
            projected = wall_band @ rot2
            score = 0.0
            for axis_idx in range(2):
                coords = projected[:, axis_idx]
                low, high = np.quantile(coords, [0.005, 0.995])
                if high > low:
                    hist, _ = np.histogram(coords, bins=64, range=(float(low), float(high)))
                    score += float(np.sum(hist.astype(np.float64) ** 2))
            if score > best_score:
                best_score = score
                xy_rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    aligned_vox = vox_pts @ xy_rotation
    return {
        "vox_pts": vox_pts,
        "vox_counts": vox_counts,
        "aligned_vox": aligned_vox,
        "xy_rotation": xy_rotation,
        "voxel_size": float(voxel_size),
        "span": span,
        "raw_height": raw_height,
        "z_lo": z_lo,
        "z_hi": z_hi,
    }


def _extract_horizontal_strata(
    aligned_vox: np.ndarray,
    voxel_size: float,
    span: float,
    z_lo: float,
    z_hi: float,
) -> tuple[float, float, tuple[float, ...]]:
    """Step 3 / Âncora (Anagnostopoulos et al., 2016): projeções X-Z e Y-Z para extrair piso e tetos."""
    az = aligned_vox[:, 2]
    az_lo, az_hi = (float(v) for v in np.quantile(az, [0.002, 0.998]))
    ah = az_hi - az_lo
    if ah <= 0:
        return z_lo, z_hi, ()

    n_z = max(24, min(120, int(round(ah / max(voxel_size, 1e-6)))))
    n_xy = max(16, min(80, int(round(span / max(2.0 * voxel_size, 1e-6)))))
    z_edges = np.linspace(az_lo, az_hi, n_z + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    dz = ah / n_z
    z_idx = np.clip(np.searchsorted(z_edges, az, side="right") - 1, 0, n_z - 1)

    x_lo, x_hi = (float(v) for v in np.quantile(aligned_vox[:, 0], [0.005, 0.995]))
    y_lo, y_hi = (float(v) for v in np.quantile(aligned_vox[:, 1], [0.005, 0.995]))
    x_idx = np.clip(((aligned_vox[:, 0] - x_lo) / max(x_hi - x_lo, 1e-6) * n_xy).astype(np.int64), 0, n_xy - 1)
    y_idx = np.clip(((aligned_vox[:, 1] - y_lo) / max(y_hi - y_lo, 1e-6) * n_xy).astype(np.int64), 0, n_xy - 1)

    # Projeções 2D nos planos X-Z e Y-Z para medir cobertura horizontal e densidade em Z.
    xz_occ = np.zeros((n_z, n_xy), dtype=bool)
    yz_occ = np.zeros((n_z, n_xy), dtype=bool)
    xz_occ[z_idx, x_idx] = True
    yz_occ[z_idx, y_idx] = True
    coverage = 0.5 * (xz_occ.mean(axis=1) + yz_occ.mean(axis=1))
    z_density = np.bincount(z_idx, minlength=n_z).astype(np.float64)
    stratum_score = z_density * coverage

    # Piso: estrato horizontal dominante no quarto inferior.
    floor_band = z_centers <= az_lo + 0.25 * ah
    floor_bin = int(np.argmax(np.where(floor_band, stratum_score, -1.0)))
    floor_mask = np.abs(az - z_centers[floor_bin]) <= 1.5 * dz
    floor_z = float(np.median(az[floor_mask])) if floor_mask.any() else z_lo

    # Tetos (inclusive rebaixados/múltiplos níveis): picos densos no terço/metade superior.
    span_above_floor = max(az_hi - floor_z, 1e-6)
    mid_band = (z_centers >= floor_z + 0.35 * span_above_floor) & (z_centers <= floor_z + 0.70 * span_above_floor)
    mid_med_density = float(np.median(z_density[mid_band])) if mid_band.any() else float(np.median(z_density))
    mid_med_score = float(np.median(stratum_score[mid_band])) if mid_band.any() else float(np.median(stratum_score))

    ceiling_levels: list[float] = []
    min_ceil_density = max(1.8 * mid_med_density, 0.015 * len(aligned_vox))
    for k in range(n_z):
        if z_centers[k] < floor_z + 0.60 * span_above_floor:
            continue
        window = stratum_score[max(0, k - 2):min(n_z, k + 3)]
        if stratum_score[k] <= 0 or stratum_score[k] < float(window.max()):
            continue
        if z_density[k] >= min_ceil_density and coverage[k] >= 0.35 and stratum_score[k] >= 2.0 * mid_med_score:
            c_mask = np.abs(az - z_centers[k]) <= 1.5 * dz
            level = float(np.median(az[c_mask])) if c_mask.any() else float(z_centers[k])
            if not any(abs(level - prev) <= 2.0 * dz for prev in ceiling_levels):
                ceiling_levels.append(level)

    ceiling_levels.sort()
    ceiling_z = max(ceiling_levels) if ceiling_levels else z_hi
    return floor_z, ceiling_z, tuple(ceiling_levels)


def _segment_planes_ransac(
    vox_pts: np.ndarray,
    vox_counts: np.ndarray,
    span: float,
    height: float,
    voxel_size: float,
    rng: np.random.Generator,
    horizontal_anchors: Sequence[float] = (),
    max_planes: int = 20,
) -> tuple[list[dict[str, Any]], float]:
    """Step 2 (Anagnostopoulos et al., 2016): segmentação planar iterativa via RANSAC em NumPy puro."""
    dist_thresh = max(0.011 * span, 0.014 * height, 1.25 * voxel_size)
    min_voxels = max(30, int(0.012 * len(vox_pts)))
    coarse_cell = max(0.15 * span, 3.0 * voxel_size)
    origin = vox_pts.min(axis=0)

    rem_pts = vox_pts.copy()
    rem_counts = vox_counts.copy()
    raw_segments: list[dict[str, Any]] = []

    batch_size = 256
    local_batch = 192
    anchor_normals = (
        np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(horizontal_anchors), 1))
        if horizontal_anchors
        else np.empty((0, 3), dtype=np.float64)
    )
    anchor_offsets = -np.asarray(horizontal_anchors, dtype=np.float64) if horizontal_anchors else np.empty((0,), dtype=np.float64)

    for _ in range(max_planes):
        n_rem = len(rem_pts)
        if n_rem < min_voxels:
            break

        # Ordena por célula 3D grossa para amostragem localizada (NAPSAC) + global.
        cg = np.floor((rem_pts - origin) / coarse_cell).astype(np.int64)
        order, _ = _grid_sort_order(cg)
        sp = rem_pts[order]
        sc = rem_counts[order]

        i0 = rng.integers(0, n_rem, size=batch_size)
        i1 = np.empty(batch_size, dtype=np.int64)
        i2 = np.empty(batch_size, dtype=np.int64)
        off1 = rng.integers(-40, 41, size=local_batch)
        off2 = rng.integers(-40, 41, size=local_batch)
        off1[off1 == 0] = 1
        off2[off2 == 0] = -1
        i1[:local_batch] = np.clip(i0[:local_batch] + off1, 0, n_rem - 1)
        i2[:local_batch] = np.clip(i0[:local_batch] + off2, 0, n_rem - 1)
        i1[local_batch:] = rng.integers(0, n_rem, size=batch_size - local_batch)
        i2[local_batch:] = rng.integers(0, n_rem, size=batch_size - local_batch)

        v1 = sp[i1] - sp[i0]
        v2 = sp[i2] - sp[i0]
        normals = np.cross(v1, v2)
        norms = np.linalg.norm(normals, axis=1)
        edge_scale = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
        valid = (edge_scale > 0.0) & (norms > 1e-3 * edge_scale)
        if valid.any():
            normals = normals[valid] / norms[valid, None]
            offsets = -np.einsum("ij,ij->i", normals, sp[i0[valid]])
        else:
            normals = np.empty((0, 3), dtype=np.float64)
            offsets = np.empty((0,), dtype=np.float64)

        if len(anchor_offsets):
            normals = np.vstack([normals, anchor_normals])
            offsets = np.concatenate([offsets, anchor_offsets])
        if len(offsets) == 0:
            break

        dists = np.abs(sp @ normals.T + offsets[None, :])
        inlier_matrix = dists <= dist_thresh
        inlier_counts = inlier_matrix.sum(axis=0)
        # MSAC: prioriza planos bem ajustados (menores resíduos) sobre planos inclinados que cruzam degraus.
        msac_scores = np.where(inlier_matrix, 1.0 - (dists / dist_thresh) ** 2, 0.0).sum(axis=0)
        msac_scores = np.where(inlier_counts >= min_voxels, msac_scores, -1.0)
        best_idx = int(msac_scores.argmax())
        if msac_scores[best_idx] <= 0.0:
            break

        mask = inlier_matrix[:, best_idx]
        # Refina plano por mínimos quadrados (SVD) sobre os inliers.
        for _ in range(2):
            in_pts = sp[mask]
            if len(in_pts) < 3:
                break
            centroid = in_pts.mean(axis=0)
            _, _, vh = np.linalg.svd(in_pts - centroid, full_matrices=False)
            normal = vh[2]
            norm_len = float(np.linalg.norm(normal))
            if norm_len <= 1e-9:
                break
            normal = normal / norm_len
            offset = -float(normal @ centroid)
            mask = np.abs(sp @ normal + offset) <= dist_thresh

        vox_count = int(mask.sum())
        if vox_count < min_voxels:
            break

        in_pts = sp[mask]
        in_counts = sc[mask]
        point_count = int(in_counts.sum())
        centroid = (in_pts * in_counts[:, None]).sum(axis=0) / max(point_count, 1)
        offset = -float(normal @ centroid)
        raw_segments.append({
            "normal": normal,
            "offset": offset,
            "centroid": centroid,
            "bbox_min": in_pts.min(axis=0),
            "bbox_max": in_pts.max(axis=0),
            "point_count": point_count,
            "voxel_count": vox_count,
            "in_pts": in_pts,
        })
        rem_pts = sp[~mask]
        rem_counts = sc[~mask]

    # Ordena os segmentos planares por número decrescente de pontos.
    raw_segments.sort(key=lambda seg: seg["point_count"], reverse=True)
    return raw_segments, float(dist_thresh)


def _planar_occupancy_2d(
    points_3d: np.ndarray,
    axis_u: np.ndarray,
    axis_v: np.ndarray,
    cell_size: float,
) -> tuple[float, float, float, float, float]:
    """Calcula extensão robusta (5%–95%) e razão de preenchimento 2D no plano local (u, v)."""
    u = points_3d @ axis_u
    v = points_3d @ axis_v
    u05, u95 = (float(val) for val in np.quantile(u, [0.05, 0.95]))
    v05, v95 = (float(val) for val in np.quantile(v, [0.05, 0.95]))
    u_span = max(u95 - u05, 1e-6)
    v_span = max(v95 - v05, 1e-6)
    nu = max(1, int(math.ceil(u_span / cell_size)))
    nv = max(1, int(math.ceil(v_span / cell_size)))
    core = (u >= u05) & (u <= u95) & (v >= v05) & (v <= v95)
    if not core.any():
        return 0.0, u05, u95, v05, v95
    ui = np.clip(((u[core] - u05) / u_span * nu).astype(np.int64), 0, nu - 1)
    vi = np.clip(((v[core] - v05) / v_span * nv).astype(np.int64), 0, nv - 1)
    occupancy = len(np.unique(ui + nu * vi)) / float(nu * nv)
    return float(occupancy), u05, u95, v05, v95


def _classify_planar_segments(
    raw_segments: list[dict[str, Any]],
    vox_pts: np.ndarray,
    xy_rotation: np.ndarray,
    room_center: np.ndarray,
    floor_z: float,
    ceiling_z: float,
    ceiling_levels: tuple[float, ...],
    height: float,
    span: float,
    voxel_size: float,
    dist_thresh: float,
    ceiling_cut: float,
) -> list[PlanarSegment]:
    """Step 4 (Anagnostopoulos et al., 2016): raciocínio contextual (orientação, altura e estatísticas)."""
    horiz_cos = math.cos(math.radians(15.0))
    vert_sin = math.sin(math.radians(15.0))
    parallel_cos = math.cos(math.radians(12.0))
    cell_2d = max(2.5 * voxel_size, 1e-5)
    floor_tol = max(0.04 * height, 1.5 * dist_thresh)
    ceil_tol = max(0.08 * height, 2.0 * dist_thresh)
    merge_dist = max(2.2 * dist_thresh, 0.06 * height)
    min_wall_voxels = max(50, int(0.025 * len(vox_pts)))
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dom_x = xy_rotation[:, 0]
    dom_y = xy_rotation[:, 1]
    aligned_xy = vox_pts[:, :2] @ xy_rotation[:2, :2]
    aligned_xy_ptp = np.ptp(np.quantile(aligned_xy, [0.01, 0.99], axis=0), axis=0)
    room_xy_area = max(float(aligned_xy_ptp[0] * aligned_xy_ptp[1]), 1e-6)

    classified: list[PlanarSegment] = []
    wall_entries: list[dict[str, Any]] = []

    for seg in raw_segments:
        normal = seg["normal"].copy()
        offset = float(seg["offset"])
        centroid = seg["centroid"].copy()
        in_pts = seg["in_pts"]
        point_count = int(seg["point_count"])
        voxel_count = int(seg["voxel_count"])
        abs_nz = abs(float(normal[2]))

        if abs_nz >= horiz_cos:
            if normal[2] < 0:
                normal = -normal
                offset = -offset
            residuals = in_pts @ normal + offset
            thickness = max(dist_thresh, float(np.quantile(np.abs(residuals), 0.95)))
            inner_t = max(dist_thresh, float(-np.quantile(residuals, 0.05)))
            outer_t = max(dist_thresh, float(np.quantile(residuals, 0.95)))
            z_med = float(np.median(in_pts[:, 2]))

            # Alinha a base local (u, v) ao eixo dominante XY do Step 1 para ocupação e limites orientados.
            u_axis = dom_x - float(dom_x @ normal) * normal
            u_len = float(np.linalg.norm(u_axis))
            if u_len <= 1e-9:
                u_axis = dom_y - float(dom_y @ normal) * normal
                u_len = float(np.linalg.norm(u_axis))
            u_axis /= max(u_len, 1e-9)
            v_axis = np.cross(normal, u_axis)
            v_axis /= max(float(np.linalg.norm(v_axis)), 1e-9)

            occ2d, u05, u95, v05, v95 = _planar_occupancy_2d(in_pts, u_axis, v_axis, cell_2d)
            horiz_extent = max(u95 - u05, v95 - v05)
            horiz_area = max(u95 - u05, 0.0) * max(v95 - v05, 0.0)
            u_all = in_pts @ u_axis
            v_all = in_pts @ v_axis

            ceil_zone = ceiling_z - max(ceiling_cut, 0.08) * height
            matches_ceil_stratum = any(abs(z_med - cz) <= ceil_tol for cz in ceiling_levels)
            is_room_scale_top = (
                z_med >= ceil_zone
                and horiz_extent >= 0.45 * span
                and horiz_area >= 0.15 * room_xy_area
                and occ2d >= 0.35
                and voxel_count >= int(0.04 * len(vox_pts))
            )
            if abs(z_med - floor_z) <= floor_tol and z_med <= floor_z + 0.12 * height and occ2d >= 0.30:
                label = "floor"
            elif (
                matches_ceil_stratum
                and horiz_area >= 0.12 * room_xy_area
                and horiz_extent >= 0.25 * span
            ) or is_room_scale_top:
                label = "ceiling"
            else:
                label = "other"

            classified.append(
                PlanarSegment(
                    normal=normal,
                    offset=offset,
                    centroid=centroid,
                    bbox_min=seg["bbox_min"],
                    bbox_max=seg["bbox_max"],
                    point_count=point_count,
                    voxel_count=voxel_count,
                    thickness=thickness,
                    inner_thickness=inner_t,
                    outer_thickness=outer_t,
                    density=occ2d,
                    tangent=u_axis,
                    bitangent=v_axis,
                    u_min=float(u_all.min()),
                    u_max=float(u_all.max()),
                    v_min=float(v_all.min()),
                    v_max=float(v_all.max()),
                    is_exterior=False,
                    label=label,
                )
            )
            continue

        if abs_nz <= vert_sin:
            n_xy = normal[:2].copy()
            n_xy_len = float(np.linalg.norm(n_xy))
            if n_xy_len <= 1e-9:
                continue
            n_xy /= n_xy_len
            # Orienta a normal horizontal para fora do centro do cômodo.
            if float((centroid[:2] - room_center[:2]) @ n_xy) < 0.0:
                normal = -normal
                offset = -offset
                n_xy = -n_xy

            tangent = np.array([-n_xy[1], n_xy[0], 0.0], dtype=np.float64)
            occ2d, u05, u95, z05, z95 = _planar_occupancy_2d(in_pts, tangent, z_axis, cell_2d)
            u_all = in_pts @ tangent
            u_min, u_max = float(u_all.min()), float(u_all.max())
            v_min, v_max = float(in_pts[:, 2].min()), float(in_pts[:, 2].max())
            u_span = max(u95 - u05, 0.0)
            z_span = max(z95 - z05, 0.0)
            z_top_ratio = (z95 - floor_z) / height
            z_cov = z_span / height

            residuals = in_pts @ normal + offset
            thickness = max(dist_thresh, float(np.quantile(np.abs(residuals), 0.95)))
            inner_t = max(dist_thresh, float(-np.quantile(residuals, 0.05)))
            outer_t = max(dist_thresh, float(np.quantile(residuals, 0.95)))

            # Mescla camadas paralelas adjacentes que também tenham altura de parede (ex.: cortinas/molduras).
            merged = False
            if z_top_ratio >= 0.65 and z_cov >= 0.40:
                for entry in wall_entries:
                    parent_n = entry["normal"]
                    parent_t = entry["tangent"]
                    if abs(float(parent_n[:2] @ n_xy)) < parallel_cos:
                        continue
                    plane_gap = abs(float(parent_n @ centroid + entry["offset"]))
                    if plane_gap > merge_dist:
                        continue
                    proj_u = in_pts @ parent_t
                    pu05, pu95 = (float(v) for v in np.quantile(proj_u, [0.05, 0.95]))
                    overlap = min(entry["u95"], pu95) - max(entry["u05"], pu05)
                    if overlap <= 0.30 * min(entry["u95"] - entry["u05"], max(pu95 - pu05, 1e-6)):
                        continue
                    rel_res = in_pts @ parent_n + entry["offset"]
                    entry["inner_thickness"] = max(entry["inner_thickness"], float(-np.quantile(rel_res, 0.05)))
                    entry["outer_thickness"] = max(entry["outer_thickness"], float(np.quantile(rel_res, 0.95)))
                    entry["thickness"] = max(entry["thickness"], entry["inner_thickness"], entry["outer_thickness"])
                    entry["point_count"] += point_count
                    entry["voxel_count"] += voxel_count
                    entry["bbox_min"] = np.minimum(entry["bbox_min"], seg["bbox_min"])
                    entry["bbox_max"] = np.maximum(entry["bbox_max"], seg["bbox_max"])
                    entry["u_min"] = min(entry["u_min"], float(proj_u.min()))
                    entry["u_max"] = max(entry["u_max"], float(proj_u.max()))
                    entry["v_min"] = min(entry["v_min"], v_min)
                    entry["v_max"] = max(entry["v_max"], v_max)
                    entry["u05"] = min(entry["u05"], pu05)
                    entry["u95"] = max(entry["u95"], pu95)
                    merged = True
                    break
            if merged:
                continue

            plane_pos = float(centroid[:2] @ n_xy)
            frac_outside = float(np.mean((vox_pts[:, :2] @ n_xy) > plane_pos + dist_thresh))
            is_exterior = frac_outside <= 0.15

            reaches_ceiling = z_top_ratio >= 0.72 or any(z95 >= cz - ceil_tol for cz in ceiling_levels)
            is_wall = (
                reaches_ceiling
                and z_cov >= 0.45
                and u_span >= 0.18 * span
                and occ2d >= 0.45
                and voxel_count >= min_wall_voxels
            )

            if is_wall:
                wall_entries.append({
                    "normal": normal,
                    "offset": offset,
                    "centroid": centroid,
                    "bbox_min": seg["bbox_min"].copy(),
                    "bbox_max": seg["bbox_max"].copy(),
                    "point_count": point_count,
                    "voxel_count": voxel_count,
                    "thickness": thickness,
                    "inner_thickness": inner_t,
                    "outer_thickness": outer_t,
                    "density": occ2d,
                    "tangent": tangent,
                    "bitangent": z_axis,
                    "u_min": u_min,
                    "u_max": u_max,
                    "v_min": v_min,
                    "v_max": v_max,
                    "u05": u05,
                    "u95": u95,
                    "is_exterior": is_exterior,
                })
            else:
                classified.append(
                    PlanarSegment(
                        normal=normal,
                        offset=offset,
                        centroid=centroid,
                        bbox_min=seg["bbox_min"],
                        bbox_max=seg["bbox_max"],
                        point_count=point_count,
                        voxel_count=voxel_count,
                        thickness=thickness,
                        inner_thickness=inner_t,
                        outer_thickness=outer_t,
                        density=occ2d,
                        tangent=tangent,
                        bitangent=z_axis,
                        u_min=u_min,
                        u_max=u_max,
                        v_min=v_min,
                        v_max=v_max,
                        is_exterior=is_exterior,
                        label="other",
                    )
                )
            continue

        # Planos inclinados (nem horizontais nem verticais).
        residuals = in_pts @ normal + offset
        thickness = max(dist_thresh, float(np.quantile(np.abs(residuals), 0.95)))
        classified.append(
            PlanarSegment(
                normal=normal,
                offset=offset,
                centroid=centroid,
                bbox_min=seg["bbox_min"],
                bbox_max=seg["bbox_max"],
                point_count=point_count,
                voxel_count=voxel_count,
                thickness=thickness,
                inner_thickness=thickness,
                outer_thickness=thickness,
                density=0.0,
                tangent=dom_x,
                bitangent=dom_y,
                u_min=0.0,
                u_max=0.0,
                v_min=0.0,
                v_max=0.0,
                is_exterior=False,
                label="other",
            )
        )

    for entry in wall_entries:
        classified.append(
            PlanarSegment(
                normal=entry["normal"],
                offset=entry["offset"],
                centroid=entry["centroid"],
                bbox_min=entry["bbox_min"],
                bbox_max=entry["bbox_max"],
                point_count=entry["point_count"],
                voxel_count=entry["voxel_count"],
                thickness=entry["thickness"],
                inner_thickness=entry["inner_thickness"],
                outer_thickness=entry["outer_thickness"],
                density=entry["density"],
                tangent=entry["tangent"],
                bitangent=entry["bitangent"],
                u_min=entry["u_min"],
                u_max=entry["u_max"],
                v_min=entry["v_min"],
                v_max=entry["v_max"],
                is_exterior=entry["is_exterior"],
                label="wall",
            )
        )

    classified.sort(key=lambda s: s.point_count, reverse=True)
    return classified


def detect_cutaway(points, wall_margin=0.02, ceiling_cut=0.12, remove_floating=True) -> CutawayModel:
    """Detecta piso, tetos e paredes estruturais via Anagnostopoulos et al. (2016)."""
    rng = np.random.default_rng(0)

    # Step 1: pré-processamento, voxelização e alinhamento XY dominante.
    prep = _preprocess_cutaway_cloud(points)
    vox_pts = prep["vox_pts"]
    vox_counts = prep["vox_counts"]
    voxel_size = prep["voxel_size"]
    span = prep["span"]

    # Step 3 (Âncora): extração de estratos horizontais (piso e tetos) via projeções X-Z e Y-Z.
    floor_z, ceiling_z, ceiling_levels = _extract_horizontal_strata(
        prep["aligned_vox"], voxel_size, span, prep["z_lo"], prep["z_hi"]
    )
    height = max(ceiling_z - floor_z, prep["raw_height"])
    if height <= 0:
        raise ValueError("--cutaway requer uma nuvem de interior com extensão em Z")

    # Step 2: segmentação planar iterativa via RANSAC em NumPy puro (ordenada por nº de pontos).
    raw_segments, dist_thresh = _segment_planes_ransac(
        vox_pts,
        vox_counts,
        span,
        height,
        voxel_size,
        rng,
        horizontal_anchors=(floor_z, *ceiling_levels),
    )

    # Step 4: raciocínio contextual para classificar piso, tetos, paredes e demais superfícies.
    room_min, room_max = np.quantile(vox_pts, [0.01, 0.99], axis=0)
    room_center = 0.5 * (room_min + room_max)
    segments = _classify_planar_segments(
        raw_segments=raw_segments,
        vox_pts=vox_pts,
        xy_rotation=prep["xy_rotation"],
        room_center=room_center,
        floor_z=floor_z,
        ceiling_z=ceiling_z,
        ceiling_levels=ceiling_levels,
        height=height,
        span=span,
        voxel_size=voxel_size,
        dist_thresh=dist_thresh,
        ceiling_cut=ceiling_cut,
    )

    floors = tuple(seg for seg in segments if seg.label == "floor")
    ceilings = tuple(seg for seg in segments if seg.label == "ceiling")
    walls = tuple(seg for seg in segments if seg.label == "wall")
    if not walls:
        raise ValueError("--cutaway não encontrou planos de parede estruturais")

    # Ajusta nível do piso usando o plano classificado como piso, se presente.
    if floors:
        floor_z = float(floors[0].centroid[2])
        floor_thickness = max(0.02 * height, floors[0].outer_thickness)
    else:
        floor_thickness = 0.02 * height
    floor_limit = floor_z + floor_thickness
    ceiling_limit = ceiling_z - ceiling_cut * height if ceiling_cut > 0.0 else float("inf")

    return CutawayModel(
        floor_z=float(floor_z),
        ceiling_z=float(ceiling_z),
        height=float(height),
        span=float(span),
        floor_limit=float(floor_limit),
        ceiling_limit=float(ceiling_limit),
        wall_margin=float(wall_margin * span),
        dist_thresh=float(dist_thresh),
        room_center=room_center,
        ceiling_levels=ceiling_levels,
        segments=tuple(segments),
        floors=floors,
        ceilings=ceilings,
        walls=walls,
        remove_floating=bool(remove_floating),
    )


def _remove_floating_fragments(points, floor_z, height, span):
    """Return a boolean mask removing disconnected fragments suspended above the floor."""
    cell = max(0.025 * span, 0.03 * height)
    if not math.isfinite(cell) or cell <= 0:
        return np.ones(len(points), dtype=bool)
    origin = points.min(axis=0)
    grid = np.floor((points - origin) / cell).astype(np.int64)
    voxels, inverse = np.unique(grid, axis=0, return_inverse=True)

    ground_limit = floor_z + 0.15 * height
    ground_voxel_ids = np.unique(inverse[points[:, 2] <= ground_limit])
    if len(ground_voxel_ids) == 0:
        return np.ones(len(points), dtype=bool)

    voxel_list = voxels.tolist()
    coord_to_idx = {tuple(v): i for i, v in enumerate(voxel_list)}
    visited = np.zeros(len(voxels), dtype=bool)
    visited[ground_voxel_ids] = True
    queue = deque(int(i) for i in ground_voxel_ids)
    neighbors = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx or dy or dz
    ]

    while queue:
        idx = queue.popleft()
        vx, vy, vz = voxel_list[idx]
        for dx, dy, dz in neighbors:
            nb = coord_to_idx.get((vx + dx, vy + dy, vz + dz))
            if nb is not None and not visited[nb]:
                visited[nb] = True
                queue.append(nb)

    keep = visited[inverse]
    return keep if keep.any() else np.ones(len(points), dtype=bool)


def cutaway_view(geometry, direction, cutaway: CutawayModel):
    """Step 5: recorte dependente da vista removendo tetos classificados e paredes voltadas à câmera."""
    pv = _import_pyvista()

    points = np.asarray(geometry.points, dtype=np.float64)
    z = points[:, 2]
    keep = z <= cutaway.ceiling_limit

    # Remove planos classificados como teto (incluindo tetos rebaixados/secundários) em limites UV orientados.
    ceil_uv_pad = cutaway.dist_thresh
    for ceil_seg in cutaway.ceilings:
        u_coord = points @ ceil_seg.tangent
        v_coord = points @ ceil_seg.bitangent
        in_uv = (
            (u_coord >= ceil_seg.u_min - ceil_uv_pad)
            & (u_coord <= ceil_seg.u_max + ceil_uv_pad)
            & (v_coord >= ceil_seg.v_min - ceil_uv_pad)
            & (v_coord <= ceil_seg.v_max + ceil_uv_pad)
        )
        signed_d = points @ ceil_seg.normal + ceil_seg.offset
        keep &= ~(in_uv & (signed_d >= -(ceil_seg.inner_thickness + cutaway.dist_thresh)))

    # Remove paredes estruturais voltadas à câmera com zona morta angular (evita cortar paredes laterais rasantes).
    cam_xy = np.asarray(direction[:2], dtype=np.float64)
    cam_xy_norm = float(np.linalg.norm(cam_xy))
    cam_xy_unit = cam_xy / cam_xy_norm if cam_xy_norm > 1e-9 else cam_xy
    facing_cos = math.sin(math.radians(5.0))
    for wall_seg in cutaway.walls:
        outward_xy = wall_seg.normal[:2]
        out_norm = float(np.linalg.norm(outward_xy))
        if out_norm <= 1e-9 or float((outward_xy / out_norm) @ cam_xy_unit) <= facing_cos:
            continue
        signed_d = points @ wall_seg.normal + wall_seg.offset
        u_coord = points @ wall_seg.tangent
        inward_cut = wall_seg.inner_thickness + cutaway.wall_margin
        tangent_pad = inward_cut + cutaway.dist_thresh
        in_tangent = (u_coord >= wall_seg.u_min - tangent_pad) & (u_coord <= wall_seg.u_max + tangent_pad)

        if wall_seg.is_exterior:
            wall_hit = in_tangent & (signed_d >= -inward_cut)
        else:
            outward_cut = wall_seg.outer_thickness + cutaway.wall_margin
            wall_hit = in_tangent & (signed_d >= -inward_cut) & (signed_d <= outward_cut)
        keep &= (z <= cutaway.floor_limit) | ~wall_hit

    if not keep.any():
        raise ValueError("--cutaway removeu todos os pontos desta vista")

    kept_points = geometry.points[keep]
    if cutaway.remove_floating:
        grounded = _remove_floating_fragments(kept_points, cutaway.floor_z, cutaway.height, cutaway.span)
        kept_indices = np.flatnonzero(keep)[grounded]
        cloud = pv.PolyData(geometry.points[kept_indices])
        for name in geometry.point_data:
            cloud.point_data[name] = geometry.point_data[name][kept_indices]
        return cloud

    cloud = pv.PolyData(kept_points)
    for name in geometry.point_data:
        cloud.point_data[name] = geometry.point_data[name][keep]
    return cloud


def quantize_pixel_art_image(rgba, resolution, palette_size):
    from PIL import Image

    pixels = np.array(rgba)
    foreground = pixels[..., 3] > 0
    if foreground.any():
        rgb = Image.fromarray(pixels[foreground, :3][None, ...])
        indexed = rgb.quantize(colors=palette_size, dither=Image.Dither.NONE)
        pixels[foreground, :3] = np.asarray(indexed.convert("RGB"))[0]
    image = Image.fromarray(pixels)
    return image.resize((resolution, resolution), Image.Resampling.NEAREST)


def save_pixel_art(rgba, output, resolution, palette_size):
    quantize_pixel_art_image(rgba, resolution, palette_size).save(output)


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


def render_polydata(source, args, scene_name: str = "scene", progress=None):
    """Renderiza um `pyvista.PolyData` em memória usando toda a pipeline isométrica/cutaway do script."""
    pv = _import_pyvista()
    from PIL import Image

    if not source.n_points or not np.isfinite(source.points).all():
        raise ValueError("o PLY deve conter pontos com coordenadas finitas")

    def _set_desc(text: str) -> None:
        if progress is not None:
            progress.set_description(text)

    def _step() -> None:
        if progress is not None:
            progress.update()

    def _warn(msg: str) -> None:
        if progress is not None:
            progress.write(msg, file=sys.stderr)
        else:
            print(msg, file=sys.stderr)

    _set_desc("Reconstruindo malha" if args.mode == "mesh" else "Preparando geometria")
    geometry, render_options = build_geometry(source, args)
    cutaway = None
    if args.cutaway:
        try:
            cutaway = detect_cutaway(
                geometry.points,
                wall_margin=args.cutaway_wall_margin,
                ceiling_cut=args.cutaway_ceiling_cut,
                remove_floating=not args.cutaway_keep_floating,
            )
        except ValueError as error:
            _warn(f"Aviso em {scene_name}: {error}; renderizando sem cutaway.")
    _step()

    _set_desc("Calculando enquadramento")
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

    output_dir = getattr(args, "output_dir", None)
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    _step()

    rendered_images: list[Image.Image] = []
    plotter = pv.Plotter(off_screen=True, window_size=(render_size, render_size))
    try:
        if cutaway is None:
            plotter.add_mesh(geometry, **render_options)
        if pixel_art:
            plotter.disable_anti_aliasing()
        for index, (angle, direction) in enumerate(directions.items()):
            _set_desc(f"Renderizando {angle}°")
            if cutaway is not None:
                try:
                    view = cutaway_view(geometry, direction, cutaway)
                except ValueError as error:
                    _warn(f"Aviso em {scene_name} ({angle}°): {error}; renderizando vista sem cutaway.")
                    view = geometry
                plotter.add_mesh(view, name="interior", render=False, reset_camera=False, **render_options)
            plotter.camera_position = (center + distance * direction, center, world_up)
            plotter.enable_parallel_projection()
            plotter.camera.parallel_scale = scale
            plotter.renderer.reset_camera_clipping_range()
            if index == 0:
                plotter.show(auto_close=False)
            else:
                plotter.render()

            rgba = plotter.screenshot(transparent_background=True, return_img=True)
            img = (
                quantize_pixel_art_image(rgba, args.resolution, args.palette_size)
                if pixel_art
                else Image.fromarray(rgba)
            )
            rendered_images.append(img)

            if output_dir is not None:
                output = Path(output_dir) / f"{scene_name}_Angulo {angle}.png"
                img.save(output, format="PNG")
                if progress is not None:
                    progress.write(str(output))
            _step()
        _set_desc("Concluído")
    finally:
        plotter.close()

    return rendered_images


def render_scene(args, progress):
    progress.set_description("Lendo PLY")
    pv = _import_pyvista()

    source = pv.read(args.input)
    if not source.n_points or not np.isfinite(source.points).all():
        raise ValueError("o PLY deve conter pontos com coordenadas finitas")
    progress.update()

    return render_polydata(source, args, scene_name=args.input.stem, progress=progress)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.exit(_run_worker(sys.argv[2:]))
    args = parse_args()
    if args.input_dir is None:
        render(args)
    else:
        render_batch(args)
