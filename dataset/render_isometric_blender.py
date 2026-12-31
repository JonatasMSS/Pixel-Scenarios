#!/usr/bin/env python3
"""Renderiza nuvens de pontos PLY em vistas isométricas usando Blender 5.x.

Suporta execução dual-entry:
- Via Python comum: localiza o executável do Blender e o inicia em modo GUI
  (padrão) ou headless (`--background` / `-b` / `--headless`).
- Diretamente dentro do Blender:
    blender --python dataset/render_isometric_blender.py -- <args>
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence
import uuid
import zlib

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
DATASET_DIR = SCRIPT_PATH.parent
REPO_ROOT = DATASET_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _extra_dir in (SCRIPTS_DIR, DATASET_DIR):
    if str(_extra_dir) not in sys.path:
        sys.path.insert(0, str(_extra_dir))

import render_isometric_pyvista as pv_renderer  # noqa: E402

ISOMETRIC_ELEVATION = pv_renderer.ISOMETRIC_ELEVATION
OPEN3D_METHODS = pv_renderer.OPEN3D_METHODS

BLENDER_ENV_VAR = "PIXEL_SCENARIO_BLENDER"
DEFAULT_BLENDER_FALLBACK = Path.home() / ".local/bin/blender"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results/Resultado_Blender"
OWNER_PROP = "pixel_scenario_owner"
ROLE_PROP = "pixel_scenario_role"
SCENE_UID_PROP = "pixel_scenario_scene_uid"
SESSION_PROP = "pixel_scenario_session_id"
MODEL_GEN_PROP = "pixel_scenario_model_gen"
GEO_KIND_PROP = "pixel_scenario_geo_kind"
PID_ATTR = "ps_pid"
VID_ATTR = "ps_vid"
RUNTIME_NS_KEY = "_pixel_scenario_runtime"
RENDER_SCENE_NAME = "PixelScenario"

MODE_ALIASES: dict[str, str] = {
    "default": "default",
    "padrao": "default",
    "padrão": "default",
    "points": "default",
    "mesh": "mesh",
    "pixel": "pixel",
    "pixel-art": "pixel",
    "voxel": "voxel",
    "hybrid": "hybrid",
    "hibrido": "hybrid",
}
CANONICAL_MODES = ("default", "mesh", "pixel", "voxel", "hybrid")
MESH_METHODS = ("blender_volume", *OPEN3D_METHODS)
ENGINES = ("auto", "BLENDER_EEVEE", "CYCLES", "BLENDER_WORKBENCH")

try:
    import bpy  # type: ignore
    from mathutils import Euler, Matrix, Vector  # type: ignore

    IN_BLENDER = True
except ImportError:
    bpy = None
    Euler = None
    Matrix = None
    Vector = None
    IN_BLENDER = False


# =============================================================================
# CLI Parsing & Blender Launcher
# =============================================================================


def resolve_blender_executable(explicit: str = "") -> str:
    """Resolve the Blender binary path from CLI flag, env var, PATH, or ~/.local/bin."""
    candidates: list[str] = []
    if explicit and explicit.strip():
        candidates.append(explicit.strip())
    env_bin = os.environ.get(BLENDER_ENV_VAR, "").strip()
    if env_bin:
        candidates.append(env_bin)
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(which_bin)
    candidates.append(str(DEFAULT_BLENDER_FALLBACK))

    for cand in candidates:
        path = Path(cand).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())

    raise RuntimeError(
        "Executável do Blender não encontrado. Informe via --blender-bin, "
        f"variável {BLENDER_ENV_VAR}, PATH ou instale em {DEFAULT_BLENDER_FALLBACK}."
    )


def _format_angle_label(angle: float) -> str:
    """Format angle cleanly for filenames (e.g., 90.0 -> '90', 45.5 -> '45.5')."""
    if float(angle).is_integer():
        return str(int(round(angle)))
    return f"{angle:g}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_isometric_blender.py",
        description="Renderizador isométrico de nuvens de pontos PLY via Blender 5.x.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--input",
        type=Path,
        default=None,
        help="arquivo PLY individual (opcional no modo GUI para selecionar direto no Blender)",
    )
    inputs.add_argument(
        "--input-dir",
        type=Path,
        help="pasta de entrada recursiva, espelhando subpastas em --output-dir",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="pasta de saída dos PNGs (padrão em --background: results/Resultado_Blender)",
    )
    parser.add_argument(
        "--background",
        "-b",
        "--headless",
        dest="background",
        action="store_true",
        help="executa o Blender em modo headless (sem GUI), renderiza e encerra",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="carrega e prepara a cena na GUI do Blender sem renderizar PNGs automaticamente",
    )
    parser.add_argument(
        "--blender-bin",
        default="",
        help=f"caminho do executável do Blender (ou env {BLENDER_ENV_VAR})",
    )
    parser.add_argument(
        "--save-blend",
        type=Path,
        default=None,
        help="opcional: salva o arquivo .blend gerado para inspeção",
    )

    # Rendering mode & appearance
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_ALIASES.keys()),
        default="default",
        help="modo de renderização (default/padrao/padrão/points, mesh, pixel/pixel-art, voxel, hybrid/hibrido)",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=4.0,
        help="diâmetro aproximado dos pontos em pixels (modos default, pixel e detalhe do hybrid)",
    )
    parser.add_argument(
        "--pixel-size",
        type=int,
        default=None,
        help="tamanho do bloco de pixelização em pixels de saída (padrão: 8 em pixel, 1 nos demais)",
    )
    parser.add_argument(
        "--palette-size",
        type=int,
        default=None,
        help="máximo de cores quantizadas (1..256; padrão: 32 em pixel ou --pixel-size > 1; quando informado explicitamente, quantiza também outros modos)",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="aresta do voxel em unidades do PLY (padrão: extensão máxima / 64)",
    )
    parser.add_argument(
        "--mesh-method",
        choices=MESH_METHODS,
        default="blender_volume",
        help="método de reconstrução no modo mesh (blender_volume nativo ou Open3D)",
    )
    parser.add_argument(
        "--mesh-voxel-size",
        type=float,
        default=0.0,
        help="tamanho do voxel de reconstrução/redução no modo mesh (0 = automático)",
    )
    parser.add_argument(
        "--open3d-python",
        default="",
        help="interpretador Python com Open3D (usado com métodos Open3D em --mesh-method)",
    )
    parser.add_argument(
        "--hybrid-base",
        choices=("voxel", "mesh"),
        default="voxel",
        help="camada estrutural sólida de base no modo hybrid",
    )
    parser.add_argument(
        "--hybrid-point-blend",
        type=float,
        default=0.65,
        help="peso da sobreposição de detalhes da nuvem de pontos no modo hybrid [0.0..1.0]",
    )

    # Camera-dependent automatic wall removal
    parser.add_argument(
        "--auto-remove-walls",
        "--cutaway",
        dest="auto_remove_walls",
        action="store_true",
        help="remove teto e paredes estruturais voltadas à câmera (Anagnostopoulos et al., 2016)",
    )
    parser.add_argument(
        "--cutaway-wall-margin",
        type=float,
        default=0.02,
        help="margem adicional para dentro da parede no recorte (fração do vão)",
    )
    parser.add_argument(
        "--cutaway-ceiling-cut",
        type=float,
        default=0.12,
        help="fração da altura removida do topo no recorte",
    )
    parser.add_argument(
        "--cutaway-keep-floating",
        action="store_true",
        help="mantém fragmentos desconexos flutuantes após a remoção de paredes/teto",
    )

    # Camera & render parameters
    parser.add_argument(
        "--angles",
        type=float,
        nargs="+",
        default=[0.0, 90.0, 180.0, 270.0],
        help="rotações em graus ao redor de Z relativas ao --azimuth inicial",
    )
    parser.add_argument(
        "--azimuth",
        type=float,
        default=45.0,
        help="azimute base da câmera em graus",
    )
    parser.add_argument(
        "--elevation",
        type=float,
        default=ISOMETRIC_ELEVATION,
        help="elevação da câmera em graus",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1.10,
        help="multiplicador de enquadramento da câmera (>= 1.0)",
    )
    parser.add_argument(
        "--target-offset",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=[0.0, 0.0, 0.0],
        help="deslocamento do point cloud alvo nos eixos X, Y, Z em unidades da cena",
    )
    parser.add_argument(
        "--target-scale",
        type=float,
        nargs=3,
        metavar=("SX", "SY", "SZ"),
        default=[1.0, 1.0, 1.0],
        help="escala inicial do point cloud alvo nos eixos X, Y, Z",
    )
    parser.add_argument(
        "--camera-projection",
        choices=("ortho", "perspective"),
        default="ortho",
        help="projeção da câmera (ortográfica isométrica ou perspectiva)",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=40.0,
        help="campo de visão em graus quando --camera-projection perspective",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="largura e altura do PNG de saída em pixels",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default="auto",
        help="motor de renderização do Blender (auto escolhe o ideal para headless/GUI)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="número de amostras de renderização (0 = automático por modo/motor)",
    )
    return parser


def parse_and_validate_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.mode = MODE_ALIASES[args.mode]

    if args.pixel_size is None:
        args.pixel_size = 8 if args.mode == "pixel" else 1
    args.palette_size_explicit = args.palette_size is not None
    if args.palette_size is None:
        args.palette_size = 32

    if args.input_dir is not None:
        if not args.input_dir.is_dir():
            parser.error(f"pasta de entrada inválida ou inexistente: {args.input_dir}")
    elif args.input is not None:
        if args.input.suffix.lower() != ".ply" or not args.input.is_file():
            parser.error(f"arquivo PLY inválido ou inexistente: {args.input}")
    elif args.background:
        default_ply = DATASET_DIR / "raw/rosedown_house.ply"
        if default_ply.is_file():
            args.input = default_ply
        else:
            parser.error("informe --input <arquivo.ply> ou --input-dir <pasta> no modo --background")

    if not math.isfinite(args.azimuth) or not -89.5 < args.elevation < 89.5:
        parser.error("use azimute finito e elevação entre -89.5° e 89.5°")
    if len(args.target_offset) != 3 or any(not math.isfinite(v) for v in args.target_offset):
        parser.error("--target-offset deve conter 3 valores finitos (X Y Z)")
    if len(args.target_scale) != 3 or any(not math.isfinite(v) or v <= 0.0 for v in args.target_scale):
        parser.error("--target-scale deve conter 3 valores finitos positivos (SX SY SZ)")
    if args.resolution < 2:
        parser.error("--resolution deve ser pelo menos 2")
    if args.pixel_size < 1 or args.pixel_size > args.resolution // 2:
        parser.error(f"--pixel-size deve estar entre 1 e {max(1, args.resolution // 2)}")
    if not 1 <= args.palette_size <= 256:
        parser.error("--palette-size deve estar entre 1 e 256")
    if not math.isfinite(args.point_size) or not 0.0 < args.point_size < args.resolution:
        parser.error("--point-size deve ser positivo e menor que --resolution")
    if not math.isfinite(args.margin) or args.margin < 1.0:
        parser.error("--margin deve ser finito e >= 1.0")
    if not math.isfinite(args.fov) or not 5.0 <= args.fov <= 150.0:
        parser.error("--fov deve estar entre 5° e 150°")
    if args.voxel_size is not None and (not math.isfinite(args.voxel_size) or args.voxel_size <= 0.0):
        parser.error("--voxel-size deve ser finito e > 0")
    if not math.isfinite(args.mesh_voxel_size) or args.mesh_voxel_size < 0.0:
        parser.error("--mesh-voxel-size deve ser finito e >= 0")
    if not math.isfinite(args.hybrid_point_blend) or not 0.0 <= args.hybrid_point_blend <= 1.0:
        parser.error("--hybrid-point-blend deve estar em [0.0, 1.0]")
    if not math.isfinite(args.cutaway_wall_margin) or not 0.0 <= args.cutaway_wall_margin < 0.5:
        parser.error("--cutaway-wall-margin deve estar em [0.0, 0.5)")
    if not math.isfinite(args.cutaway_ceiling_cut) or not 0.0 <= args.cutaway_ceiling_cut < 0.8:
        parser.error("--cutaway-ceiling-cut deve estar em [0.0, 0.8)")
    if args.samples < 0:
        parser.error("--samples deve ser >= 0")
    if not args.angles or any(not math.isfinite(a) for a in args.angles):
        parser.error("--angles deve conter ângulos finitos")

    return args


def launch_blender_subprocess(raw_argv: Sequence[str], args: argparse.Namespace) -> int:
    """Spawn Blender with this script in GUI or headless background mode."""
    blender_bin = resolve_blender_executable(args.blender_bin)
    cmd = [blender_bin, "--python-exit-code", "1"]
    if args.background:
        cmd.extend(["--background", "--factory-startup"])
    cmd.extend(["--python", str(SCRIPT_PATH), "--", *raw_argv])

    mode_label = "headless (--background)" if args.background else "GUI"
    print(f"[Pixel Scenario] Iniciando Blender ({mode_label}): {blender_bin}", flush=True)
    proc = subprocess.run(cmd)
    return int(proc.returncode)


# =============================================================================
# Pure-NumPy PLY Reader, Color Math, Cutaway Mask & Pixelization
# =============================================================================


_PLY_TYPE_MAP: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def srgb_u8_to_linear_rgba(colors_srgb: np.ndarray) -> np.ndarray:
    """Convert (N, 3) uint8 sRGB colors to (N, 4) float32 linear RGBA for Blender."""
    c = colors_srgb.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    rgba = np.ones((len(c), 4), dtype=np.float32)
    rgba[:, :3] = np.clip(lin, 0.0, 1.0)
    return rgba


def load_ply_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a PLY point cloud (ASCII or binary little/big endian) into (points, colors_srgb).

    Returns:
        points: (N, 3) float64 XYZ coordinates (right-handed, exact PLY coordinates).
        colors_srgb: (N, 3) uint8 RGB values in [0, 255].
    """
    with path.open("rb") as fh:
        first = fh.readline().decode("ascii", errors="replace").strip()
        if first != "ply":
            raise ValueError(f"Arquivo PLY inválido (cabeçalho '{first}'): {path}")

        fmt: str | None = None
        current_element: str | None = None
        vertex_count = 0
        vertex_props: list[tuple[str, str]] = []
        vertex_has_list = False

        while True:
            raw_line = fh.readline()
            if not raw_line:
                raise ValueError(f"Cabeçalho PLY incompleto (sem end_header): {path}")
            line = raw_line.decode("ascii", errors="replace").strip()
            if not line or line.startswith("comment") or line.startswith("obj_info"):
                continue
            if line == "end_header":
                break
            tokens = line.split()
            if tokens[0] == "format" and len(tokens) >= 2:
                fmt = tokens[1]
            elif tokens[0] == "element" and len(tokens) >= 3:
                current_element = tokens[1]
                if current_element == "vertex":
                    vertex_count = int(tokens[2])
            elif tokens[0] == "property" and current_element == "vertex":
                if tokens[1] == "list":
                    vertex_has_list = True
                elif len(tokens) >= 3:
                    vertex_props.append((tokens[1], tokens[2]))

        if vertex_count <= 0:
            raise ValueError(f"PLY sem vértices: {path}")
        if vertex_has_list or fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError(f"Formato PLY não suportado diretamente ({fmt}): {path}")

        prop_names = [name for _, name in vertex_props]
        if not all(axis in prop_names for axis in ("x", "y", "z")):
            raise ValueError(f"PLY não contém propriedades x, y, z: {path}")

        if fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                row_line = fh.readline()
                if not row_line:
                    break
                rows.append(row_line.decode("ascii", errors="replace").split())
            if len(rows) < vertex_count:
                raise ValueError(f"PLY ASCII truncado ({len(rows)}/{vertex_count} vértices): {path}")
            table = np.asarray(rows, dtype=np.float64)
            idx_map = {name: i for i, name in enumerate(prop_names)}
            points = np.column_stack((table[:, idx_map["x"]], table[:, idx_map["y"]], table[:, idx_map["z"]]))
            colors = _extract_colors_from_columns(
                {name: (table[:, i], ptype) for i, (ptype, name) in enumerate(vertex_props)},
                vertex_count,
            )
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            fields = []
            for ptype, pname in vertex_props:
                if ptype not in _PLY_TYPE_MAP:
                    raise ValueError(f"Tipo PLY desconhecido '{ptype}' em {path}")
                fields.append((pname, endian + _PLY_TYPE_MAP[ptype]))
            dtype = np.dtype(fields)
            payload = fh.read(vertex_count * dtype.itemsize)
            if len(payload) < vertex_count * dtype.itemsize:
                raise ValueError(f"PLY binário truncado em {path}")
            arr = np.frombuffer(payload, dtype=dtype, count=vertex_count)
            points = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64, copy=False)
            colors = _extract_colors_from_columns(
                {pname: (arr[pname], ptype) for ptype, pname in vertex_props},
                vertex_count,
            )

    if not np.isfinite(points).all():
        finite = np.isfinite(points).all(axis=1)
        if not finite.any():
            raise ValueError(f"PLY contém apenas coordenadas não finitas: {path}")
        points = points[finite]
        colors = colors[finite]
    return np.ascontiguousarray(points, dtype=np.float64), np.ascontiguousarray(colors, dtype=np.uint8)


def write_ply_point_cloud(path: Path, points: np.ndarray, colors_srgb: np.ndarray) -> None:
    """Write a binary little-endian PLY point cloud with float32 XYZ and uint8 RGB.

    Writes atomically via a temporary file in ``path.parent`` and ``os.replace``.
    """
    out_path = Path(path)
    pts = np.asarray(points, dtype=np.float64)
    cols = np.asarray(colors_srgb)

    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points deve ter shape (N, 3), recebido {pts.shape}")
    n_verts = int(pts.shape[0])
    if n_verts <= 0:
        raise ValueError("points não pode estar vazio (N deve ser > 0)")
    if cols.ndim != 2 or cols.shape != (n_verts, 3):
        raise ValueError(f"colors_srgb deve ter shape ({n_verts}, 3), recebido {cols.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("points contém coordenadas não finitas (NaN ou Inf)")
    if float(np.abs(pts).max()) > float(np.finfo(np.float32).max):
        raise ValueError("points excede o intervalo finito de float32")

    pts32 = np.ascontiguousarray(pts, dtype=np.float32)

    if np.issubdtype(cols.dtype, np.floating):
        if not np.isfinite(cols).all():
            raise ValueError("colors_srgb contém valores não finitos (NaN ou Inf)")
        cols_u8 = np.rint(np.clip(cols, 0.0, 255.0)).astype(np.uint8)
    else:
        cols_u8 = np.clip(cols, 0, 255).astype(np.uint8)

    ply_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    buf = np.empty(n_verts, dtype=ply_dtype)
    buf["x"] = pts32[:, 0]
    buf["y"] = pts32[:, 1]
    buf["z"] = pts32[:, 2]
    buf["red"] = cols_u8[:, 0]
    buf["green"] = cols_u8[:, 1]
    buf["blue"] = cols_u8[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_verts}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{out_path.stem}_",
            suffix=".ply.tmp",
            dir=str(out_path.parent),
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(header)
            buf.tofile(tf)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _extract_colors_from_columns(
    columns: dict[str, tuple[np.ndarray, str]],
    count: int,
) -> np.ndarray:
    """Extract (N, 3) uint8 sRGB colors from standard PLY color property names."""
    triplets = (
        ("red", "green", "blue"),
        ("r", "g", "b"),
        ("diffuse_red", "diffuse_green", "diffuse_blue"),
    )
    for r_key, g_key, b_key in triplets:
        if r_key in columns and g_key in columns and b_key in columns:
            r_arr, r_type = columns[r_key]
            g_arr, _ = columns[g_key]
            b_arr, _ = columns[b_key]
            rgb = np.column_stack((r_arr, g_arr, b_arr)).astype(np.float64, copy=False)
            if r_type in ("float", "float32", "double", "float64") and float(rgb.max()) <= 1.0 + 1e-6:
                rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0)
            else:
                rgb = np.rint(np.clip(rgb, 0.0, 255.0))
            return rgb.astype(np.uint8)
    return np.full((count, 3), 235, dtype=np.uint8)


def compute_cutaway_mask(
    points: np.ndarray,
    direction: Sequence[float],
    cutaway: pv_renderer.CutawayModel,
) -> np.ndarray:
    """Pure-NumPy Step 5 (Anagnostopoulos et al., 2016) camera-dependent wall & ceiling mask."""
    pts = np.asarray(points, dtype=np.float64)
    z = pts[:, 2]
    keep = z <= cutaway.ceiling_limit

    # Remove classified ceilings (including multi-level/dropped ceilings) within oriented UV bounds.
    ceil_uv_pad = cutaway.dist_thresh
    for ceil_seg in cutaway.ceilings:
        u_coord = pts @ ceil_seg.tangent
        v_coord = pts @ ceil_seg.bitangent
        in_uv = (
            (u_coord >= ceil_seg.u_min - ceil_uv_pad)
            & (u_coord <= ceil_seg.u_max + ceil_uv_pad)
            & (v_coord >= ceil_seg.v_min - ceil_uv_pad)
            & (v_coord <= ceil_seg.v_max + ceil_uv_pad)
        )
        signed_d = pts @ ceil_seg.normal + ceil_seg.offset
        keep &= ~(in_uv & (signed_d >= -(ceil_seg.inner_thickness + cutaway.dist_thresh)))

    # Remove structural walls facing the active camera (with 5-deg edge-on angular deadzone).
    cam_xy = np.asarray(direction[:2], dtype=np.float64)
    cam_xy_norm = float(np.linalg.norm(cam_xy))
    cam_xy_unit = cam_xy / cam_xy_norm if cam_xy_norm > 1e-9 else cam_xy
    facing_cos = math.sin(math.radians(5.0))
    for wall_seg in cutaway.walls:
        outward_xy = wall_seg.normal[:2]
        out_norm = float(np.linalg.norm(outward_xy))
        if out_norm <= 1e-9 or float((outward_xy / out_norm) @ cam_xy_unit) <= facing_cos:
            continue
        signed_d = pts @ wall_seg.normal + wall_seg.offset
        u_coord = pts @ wall_seg.tangent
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
        raise ValueError("--auto-remove-walls removeu todos os pontos desta vista")

    if cutaway.remove_floating:
        kept_idx = np.flatnonzero(keep)
        grounded = pv_renderer._remove_floating_fragments(
            pts[kept_idx], cutaway.floor_z, cutaway.height, cutaway.span
        )
        final_mask = np.zeros(len(pts), dtype=bool)
        final_mask[kept_idx[grounded]] = True
        return final_mask
    return keep


def voxelize_point_cloud_with_groups(
    points: np.ndarray,
    colors_srgb: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast pure-NumPy 3D voxel aggregation returning (centers, mean_rgb, point_order, group_bounds)."""
    pts = np.asarray(points, dtype=np.float64)
    cols = np.asarray(colors_srgb, dtype=np.float64)
    if len(pts) == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0,), dtype=np.int64),
            np.zeros((1,), dtype=np.int64),
        )
    origin = pts.min(axis=0)
    grid = np.floor((pts - origin) / voxel_size).astype(np.int64)
    order, sorted_keys = pv_renderer._grid_sort_order(grid)
    boundaries = np.empty(len(order), dtype=bool)
    boundaries[0] = True
    if sorted_keys is not None:
        boundaries[1:] = sorted_keys[1:] != sorted_keys[:-1]
    else:
        sorted_grid = grid[order]
        boundaries[1:] = np.any(sorted_grid[1:] != sorted_grid[:-1], axis=1)
    starts = np.flatnonzero(boundaries)
    bounds = np.append(starts, len(order))
    counts = np.diff(bounds)
    uniq_cells = grid[order[starts]]
    centers = origin + (uniq_cells.astype(np.float64) + 0.5) * voxel_size
    mean_cols = np.add.reduceat(cols[order], starts, axis=0) / counts[:, None]
    return (
        centers.astype(np.float32),
        np.rint(np.clip(mean_cols, 0.0, 255.0)).astype(np.uint8),
        order,
        bounds,
    )


def voxelize_point_cloud(
    points: np.ndarray,
    colors_srgb: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast pure-NumPy 3D voxel aggregation computing voxel centers and mean uint8 RGB."""
    centers, rgb, _, _ = voxelize_point_cloud_with_groups(points, colors_srgb, voxel_size)
    return centers, rgb


def quantize_median_cut(rgb_u8: np.ndarray, max_colors: int) -> np.ndarray:
    """Deterministic pure-NumPy Median Cut color quantizer (no PIL dependency)."""
    if len(rgb_u8) == 0:
        return rgb_u8.copy()
    max_colors = max(1, int(max_colors))
    packed = (
        (rgb_u8[:, 0].astype(np.uint32) << 16)
        | (rgb_u8[:, 1].astype(np.uint32) << 8)
        | rgb_u8[:, 2].astype(np.uint32)
    )
    uniq_packed, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
    if len(uniq_packed) <= max_colors:
        return rgb_u8.copy()

    uniq_rgb = np.column_stack(
        (
            (uniq_packed >> 16) & 0xFF,
            (uniq_packed >> 8) & 0xFF,
            uniq_packed & 0xFF,
        )
    ).astype(np.float64)
    weights = counts.astype(np.float64)
    buckets: list[np.ndarray] = [np.arange(len(uniq_rgb), dtype=np.int64)]

    while len(buckets) < max_colors:
        best_bi = -1
        best_score = -1.0
        best_ch = 0
        for bi, idxs in enumerate(buckets):
            if len(idxs) <= 1:
                continue
            sub = uniq_rgb[idxs]
            ranges = sub.max(axis=0) - sub.min(axis=0)
            ch = int(np.argmax(ranges))
            rng = float(ranges[ch])
            if rng <= 0.0:
                continue
            score = rng * math.log1p(float(weights[idxs].sum()))
            if score > best_score:
                best_score = score
                best_bi = bi
                best_ch = ch
        if best_bi < 0:
            break

        idxs = buckets.pop(best_bi)
        order = np.argsort(uniq_rgb[idxs, best_ch], kind="mergesort")
        ordered = idxs[order]
        cum_w = np.cumsum(weights[ordered])
        split = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
        split = max(1, min(len(ordered) - 1, split))
        buckets.append(ordered[:split])
        buckets.append(ordered[split:])

    mapped = np.empty((len(uniq_rgb), 3), dtype=np.uint8)
    for idxs in buckets:
        w = weights[idxs]
        mean_color = (uniq_rgb[idxs] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1.0)
        mapped[idxs] = np.rint(np.clip(mean_color, 0.0, 255.0)).astype(np.uint8)
    return mapped[inv]


def pixelize_rgba(
    rgba: np.ndarray,
    resolution: int,
    pixel_size: int,
    palette_size: int,
    already_grid: bool = False,
) -> np.ndarray:
    """Apply crisp block pixelation, alpha thresholding, Median Cut quantization, and NN upscale."""
    grid_res = max(2, int(round(resolution / max(1, pixel_size))))
    if already_grid and rgba.shape[0] == grid_res and rgba.shape[1] == grid_res:
        grid = rgba.copy()
        fg = grid[..., 3] >= 128
        grid[..., 3] = np.where(fg, 255, 0).astype(np.uint8)
        grid[~fg, :3] = 0
    else:
        src_h, src_w = rgba.shape[:2]
        by = (np.arange(src_h) * grid_res) // src_h
        bx = (np.arange(src_w) * grid_res) // src_w
        cell_id = (by[:, None] * grid_res + bx[None, :]).ravel()
        flat_rgba = rgba.reshape((-1, 4)).astype(np.float64)
        n_cells = grid_res * grid_res

        cell_count = np.bincount(cell_id, minlength=n_cells).astype(np.float64)
        alpha_sum = np.bincount(cell_id, weights=flat_rgba[:, 3], minlength=n_cells)
        alpha_mean = alpha_sum / np.maximum(cell_count, 1.0)

        fg_weight = flat_rgba[:, 3]
        fg_w_sum = np.bincount(cell_id, weights=fg_weight, minlength=n_cells)
        grid = np.zeros((n_cells, 4), dtype=np.uint8)
        fg_cells = (alpha_mean >= 112.0) & (fg_w_sum > 0.0)
        for ch in range(3):
            ch_sum = np.bincount(cell_id, weights=flat_rgba[:, ch] * fg_weight, minlength=n_cells)
            ch_val = np.where(fg_cells, ch_sum / np.maximum(fg_w_sum, 1.0), 0.0)
            grid[:, ch] = np.rint(np.clip(ch_val, 0.0, 255.0)).astype(np.uint8)
        grid[:, 3] = np.where(fg_cells, 255, 0).astype(np.uint8)
        grid = grid.reshape((grid_res, grid_res, 4))

    fg_mask = grid[..., 3] > 0
    if fg_mask.any():
        grid[fg_mask, :3] = quantize_median_cut(grid[fg_mask, :3], palette_size)

    iy = (np.arange(resolution) * grid_res) // resolution
    ix = (np.arange(resolution) * grid_res) // resolution
    return np.ascontiguousarray(grid[iy[:, None], ix[None, :]], dtype=np.uint8)


def write_png_rgba(path: Path, rgba: np.ndarray) -> None:
    """Write an (H, W, 4) uint8 RGBA image to PNG using Python stdlib only."""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    height, width, channels = arr.shape
    if channels != 4:
        raise ValueError(f"Esperado RGBA (H, W, 4), recebido {arr.shape}")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


# =============================================================================
# Blender Scene, Geometry Nodes, Shaders, Camera & Live GUI State
# =============================================================================


if IN_BLENDER:

    def _find_socket(sockets, name: str, socket_type: str | None = None):
        for sock in sockets:
            if sock.name == name and (socket_type is None or sock.type == socket_type):
                return sock
        return sockets[name]

    def _ensure_mat_tree(mat):
        if mat.node_tree is None:
            mat.use_nodes = True
        return mat.node_tree

    def _mark_owned(datablock, role: str | None = None, scene_uid: str | None = None) -> Any:
        if datablock is not None:
            datablock[OWNER_PROP] = True
            if role is not None:
                datablock[ROLE_PROP] = role
            if scene_uid is not None:
                datablock[SCENE_UID_PROP] = scene_uid
        return datablock

    def _is_owned(datablock) -> bool:
        try:
            return bool(datablock is not None and datablock.get(OWNER_PROP, False) is True)
        except Exception:
            return False

    def _is_owned_scene(scene) -> bool:
        if not (_is_owned(scene) and bool(scene.get(SCENE_UID_PROP, ""))):
            return False
        reg = _get_runtime_registry()
        active_ptr = int(reg.get("active_scene_ptr", 0) or 0)
        if active_ptr:
            return int(scene.as_pointer()) == active_ptr
        return True

    def _get_runtime_registry() -> dict[str, Any]:
        """Process-wide runtime registry shared across importlib.reload and fresh module executions."""
        ns = bpy.app.driver_namespace
        reg = ns.get(RUNTIME_NS_KEY)
        if not isinstance(reg, dict):
            reg = {
                "registered_classes": (),
                "active_timer": None,
                "active_session_id": "",
                "active_scene_uid": "",
                "active_scene_ptr": 0,
                "model_generation": 0,
            }
            ns[RUNTIME_NS_KEY] = reg
        elif "active_scene_ptr" not in reg:
            reg["active_scene_ptr"] = 0
        return reg

    def _cancel_active_timer() -> None:
        reg = _get_runtime_registry()
        timer_fn = reg.get("active_timer")
        if timer_fn is not None:
            try:
                if bpy.app.timers.is_registered(timer_fn):
                    bpy.app.timers.unregister(timer_fn)
            except Exception:
                pass
            reg["active_timer"] = None
        if "STATE" in globals():
            STATE.trailing_timer_scheduled = False
            STATE.pending_timer_token = None

    def _find_owned_scene(scene_uid: str = "", scene_ptr: int = 0):
        if scene_ptr:
            for sc in bpy.data.scenes:
                if int(sc.as_pointer()) == scene_ptr and _is_owned(sc) and (
                    not scene_uid or sc.get(SCENE_UID_PROP) == scene_uid
                ):
                    return sc
            return None
        if scene_uid:
            for sc in bpy.data.scenes:
                if _is_owned(sc) and sc.get(SCENE_UID_PROP) == scene_uid:
                    return sc
        return None

    def _get_or_create_renderer_scene():
        """Return a dedicated renderer-owned Scene bound by identity (never adopting unowned/FULL_COPY scenes)."""
        reg = _get_runtime_registry()
        active_ptr = int(reg.get("active_scene_ptr", 0) or 0)
        active_uid = str(reg.get("active_scene_uid", ""))
        ps_scene = _find_owned_scene(scene_uid=active_uid, scene_ptr=active_ptr) if active_ptr else None
        if ps_scene is None and not active_ptr:
            ps_scene = _find_owned_scene(scene_uid=active_uid)
        if ps_scene is None:
            # If no previously bound scene survives (or none existed), create a fresh owned scene.
            uid = uuid.uuid4().hex
            ps_scene = _mark_owned(bpy.data.scenes.new(RENDER_SCENE_NAME), role="scene", scene_uid=uid)
        reg["active_scene_uid"] = str(ps_scene[SCENE_UID_PROP])
        reg["active_scene_ptr"] = int(ps_scene.as_pointer())
        if bpy.context.window is not None and bpy.context.window.scene != ps_scene:
            bpy.context.window.scene = ps_scene
        return ps_scene

    def _ensure_collection(scene, role: str, display_name: str):
        """Resolve or create an owned collection by role custom property (independent of display name)."""
        scene_uid = str(scene.get(SCENE_UID_PROP, ""))
        col = None
        for child in scene.collection.children:
            if _is_owned(child) and child.get(ROLE_PROP) == role:
                col = child
                break
        if col is None:
            for existing in bpy.data.collections:
                if (
                    _is_owned(existing)
                    and existing.get(ROLE_PROP) == role
                    and (not scene_uid or existing.get(SCENE_UID_PROP) == scene_uid)
                ):
                    col = existing
                    break
        if col is None:
            col = _mark_owned(bpy.data.collections.new(display_name), role=role, scene_uid=scene_uid)
        if col not in tuple(scene.collection.children):
            scene.collection.children.link(col)
        return col

    def _prune_owned_datablocks() -> None:
        """Remove zero-user datablocks created by this renderer without touching user data."""
        collections = (
            bpy.data.node_groups,
            bpy.data.meshes,
            bpy.data.cameras,
            bpy.data.lights,
            bpy.data.materials,
            bpy.data.worlds,
        )
        while True:
            removed = False
            for collection in collections:
                for db in list(collection):
                    if db.users == 0 and _is_owned(db):
                        collection.remove(db)
                        removed = True
            if not removed:
                break

    def _clear_collection(col) -> None:
        for obj in list(col.objects):
            if not _is_owned(obj):
                continue
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0 and _is_owned(data):
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Light):
                    bpy.data.lights.remove(data)
                elif isinstance(data, bpy.types.Camera):
                    bpy.data.cameras.remove(data)
        _prune_owned_datablocks()

    def _remove_unused_owned_mesh(role: str) -> None:
        for existing in list(bpy.data.meshes):
            if existing.users == 0 and _is_owned(existing) and existing.get(ROLE_PROP) == role:
                bpy.data.meshes.remove(existing)

    def _set_active_vertex_color(mesh, col_attr) -> None:
        try:
            mesh.color_attributes.active_color = col_attr
            idx = mesh.color_attributes.find(col_attr.name)
            if idx >= 0:
                mesh.color_attributes.render_color_index = idx
        except Exception:
            pass

    def _attach_int_point_attr(mesh, name: str, values: np.ndarray | None) -> None:
        if values is None or len(values) == 0:
            return
        attr = mesh.attributes.new(name=name, type="INT", domain="POINT")
        attr.data.foreach_set("value", np.ascontiguousarray(values, dtype=np.int32))

    def _mesh_grouped_centers_f64(mesh, verts_per_group: int) -> np.ndarray:
        """Compute exact float64 mean centers from a generated float32 grouped-vertex mesh."""
        n_verts = len(mesh.vertices)
        if n_verts == 0 or n_verts % verts_per_group != 0:
            return np.empty((0, 3), dtype=np.float64)
        co = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        return co.reshape((-1, verts_per_group, 3)).astype(np.float64).sum(axis=1) / float(verts_per_group)

    def _create_or_update_point_mesh(
        mesh_name: str,
        points: np.ndarray,
        colors_lin_rgba: np.ndarray,
        id_attr: tuple[str, np.ndarray] | None = None,
    ):
        """Create a Blender Mesh containing vertices, FLOAT_COLOR 'Col', and optional INT point IDs."""
        _remove_unused_owned_mesh(mesh_name)
        mesh = _mark_owned(bpy.data.meshes.new(mesh_name), role=mesh_name)
        pts32 = np.ascontiguousarray(points, dtype=np.float32)
        n = len(pts32)
        if n > 0:
            mesh.vertices.add(n)
            mesh.vertices.foreach_set("co", pts32.ravel())
        col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        if n > 0:
            col_attr.data.foreach_set("color", np.ascontiguousarray(colors_lin_rgba, dtype=np.float32).ravel())
        _set_active_vertex_color(mesh, col_attr)
        if id_attr is not None and n > 0:
            _attach_int_point_attr(mesh, id_attr[0], id_attr[1])
        mesh.update()
        return mesh

    def _create_billboard_quad_mesh(
        mesh_name: str,
        points: np.ndarray,
        colors_lin_rgba: np.ndarray,
        radius: float,
        direction: Sequence[float],
        point_ids: np.ndarray | None = None,
    ):
        """Build realized camera-facing vertex-colored quads (full RGB fidelity in Workbench)."""
        _remove_unused_owned_mesh(mesh_name)
        mesh = _mark_owned(bpy.data.meshes.new(mesh_name), role=mesh_name)
        pts = np.ascontiguousarray(points, dtype=np.float32)
        n = len(pts)
        if n == 0:
            mesh.update()
            return mesh

        view_dir = np.asarray(direction, dtype=np.float64)
        vn = float(np.linalg.norm(view_dir))
        view_unit = view_dir / vn if vn > 1e-9 else np.array([0.0, 0.0, 1.0])
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(world_up, view_unit)
        rn = float(np.linalg.norm(right))
        right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up = np.cross(view_unit, right)
        up /= max(float(np.linalg.norm(up)), 1e-9)

        r = float(radius)
        offsets = np.array(
            [
                (-right - up) * r,
                (right - up) * r,
                (right + up) * r,
                (-right + up) * r,
            ],
            dtype=np.float32,
        )
        verts = (pts[:, None, :] + offsets[None, :, :]).reshape((-1, 3))
        loop_verts = np.arange(n * 4, dtype=np.int32)
        loop_starts = np.arange(0, n * 4, 4, dtype=np.int32)
        loop_totals = np.full(n, 4, dtype=np.int32)

        mesh.vertices.add(n * 4)
        mesh.vertices.foreach_set("co", verts.ravel())
        mesh.loops.add(n * 4)
        mesh.loops.foreach_set("vertex_index", loop_verts)
        mesh.polygons.add(n)
        mesh.polygons.foreach_set("loop_start", loop_starts)
        mesh.polygons.foreach_set("loop_total", loop_totals)
        mesh.update()

        cols = np.repeat(np.ascontiguousarray(colors_lin_rgba, dtype=np.float32), 4, axis=0)
        col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        col_attr.data.foreach_set("color", cols.ravel())
        _set_active_vertex_color(mesh, col_attr)
        if point_ids is not None:
            _attach_int_point_attr(mesh, PID_ATTR, np.repeat(np.asarray(point_ids, dtype=np.int32), 4))
        return mesh

    _UNIT_CUBE_VERTS = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    _UNIT_CUBE_QUADS = np.array(
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [1, 2, 6, 5],
            [0, 4, 7, 3],
        ],
        dtype=np.int32,
    )

    def _create_voxel_cube_mesh(
        mesh_name: str,
        centers: np.ndarray,
        colors_lin_rgba: np.ndarray,
        cube_size: float,
        voxel_ids: np.ndarray | None = None,
    ):
        """Build realized vertex-colored 3D voxel cubes (full RGB fidelity in Workbench)."""
        _remove_unused_owned_mesh(mesh_name)
        mesh = _mark_owned(bpy.data.meshes.new(mesh_name), role=mesh_name)
        ctrs = np.ascontiguousarray(centers, dtype=np.float32)
        n = len(ctrs)
        if n == 0:
            mesh.update()
            return mesh

        verts = (ctrs[:, None, :] + (_UNIT_CUBE_VERTS * float(cube_size))[None, :, :]).reshape((-1, 3))
        base_idx = (np.arange(n, dtype=np.int32) * 8)[:, None, None]
        quads = (base_idx + _UNIT_CUBE_QUADS[None, :, :]).reshape((-1, 4))
        n_faces = n * 6

        mesh.vertices.add(n * 8)
        mesh.vertices.foreach_set("co", verts.ravel())
        mesh.loops.add(n_faces * 4)
        mesh.loops.foreach_set("vertex_index", quads.ravel())
        mesh.polygons.add(n_faces)
        mesh.polygons.foreach_set("loop_start", np.arange(0, n_faces * 4, 4, dtype=np.int32))
        mesh.polygons.foreach_set("loop_total", np.full(n_faces, 4, dtype=np.int32))
        mesh.update()

        cols = np.repeat(np.ascontiguousarray(colors_lin_rgba, dtype=np.float32), 8, axis=0)
        col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        col_attr.data.foreach_set("color", cols.ravel())
        _set_active_vertex_color(mesh, col_attr)
        if voxel_ids is not None:
            _attach_int_point_attr(mesh, VID_ATTR, np.repeat(np.asarray(voxel_ids, dtype=np.int32), 8))
        return mesh

    def _create_triangle_mesh(
        mesh_name: str,
        vertices: np.ndarray,
        triangles: np.ndarray,
        colors_srgb_f32: np.ndarray,
    ):
        """Create a Blender triangle Mesh with per-vertex linear 'Col' attribute."""
        _remove_unused_owned_mesh(mesh_name)
        mesh = _mark_owned(bpy.data.meshes.new(mesh_name), role=mesh_name)
        verts = np.ascontiguousarray(vertices, dtype=np.float32)
        tris = np.ascontiguousarray(triangles, dtype=np.int32)
        n_v = len(verts)
        n_f = len(tris)
        mesh.vertices.add(n_v)
        mesh.vertices.foreach_set("co", verts.ravel())
        mesh.loops.add(n_f * 3)
        mesh.loops.foreach_set("vertex_index", tris.ravel())
        mesh.polygons.add(n_f)
        mesh.polygons.foreach_set("loop_start", np.arange(0, n_f * 3, 3, dtype=np.int32))
        mesh.polygons.foreach_set("loop_total", np.full(n_f, 3, dtype=np.int32))
        mesh.polygons.foreach_set("use_smooth", np.ones(n_f, dtype=bool))
        mesh.update()

        u8 = np.rint(np.clip(colors_srgb_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgba = srgb_u8_to_linear_rgba(u8)
        col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        col_attr.data.foreach_set("color", rgba.ravel())
        _set_active_vertex_color(mesh, col_attr)
        return mesh

    def _ensure_owned_material(role: str, display_name: str):
        # Only reuse an owned material if it has zero active users so external/FULL_COPY materials
        # are never cleared or mutated in place.
        for existing in bpy.data.materials:
            if existing.users == 0 and _is_owned(existing) and existing.get(ROLE_PROP) == role:
                return existing
        return _mark_owned(bpy.data.materials.new(display_name), role=role)

    def _replace_owned_node_group(role: str, display_name: str):
        # Never remove a node group that still has users (e.g., referenced by a FULL_COPY scene).
        for existing in list(bpy.data.node_groups):
            if existing.users == 0 and _is_owned(existing) and existing.get(ROLE_PROP) == role:
                bpy.data.node_groups.remove(existing)
        return _mark_owned(bpy.data.node_groups.new(display_name, "GeometryNodeTree"), role=role)

    def _make_unlit_point_material(name: str = "PixelScenario_PointMat"):
        mat = _ensure_owned_material(name, name)
        nt = _ensure_mat_tree(mat)
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Col"
        attr.attribute_type = "GEOMETRY"
        nt.links.new(attr.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        return mat

    def _make_shaded_material(
        name: str,
        attribute_type: str = "GEOMETRY",
        roughness: float = 0.78,
        ao_distance: float = 0.0,
        ao_strength: float = 0.0,
    ):
        mat = _ensure_owned_material(name, name)
        nt = _ensure_mat_tree(mat)
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = roughness
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.14
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Col"
        attr.attribute_type = attribute_type

        if ao_distance > 0.0 and ao_strength > 0.0:
            ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao.samples = 8
            ao.inputs["Distance"].default_value = ao_distance
            nt.links.new(attr.outputs["Color"], ao.inputs["Color"])

            mix_ao = nt.nodes.new("ShaderNodeMix")
            mix_ao.data_type = "RGBA"
            mix_ao.blend_type = "MULTIPLY"
            _find_socket(mix_ao.inputs, "Factor", "VALUE").default_value = ao_strength
            nt.links.new(attr.outputs["Color"], _find_socket(mix_ao.inputs, "A", "RGBA"))
            nt.links.new(ao.outputs["Color"], _find_socket(mix_ao.inputs, "B", "RGBA"))
            nt.links.new(_find_socket(mix_ao.outputs, "Result", "RGBA"), bsdf.inputs["Base Color"])
        else:
            nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])

        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    def _make_hybrid_point_material(
        blend: float,
        ao_distance: float,
        name: str = "PixelScenario_HybridPointsMat",
    ):
        """Blend crisp RGB point detail with subtle AO + isometric directional shading."""
        mat = _ensure_owned_material(name, name)
        nt = _ensure_mat_tree(mat)
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Col"
        attr.attribute_type = "GEOMETRY"

        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = max(ao_distance, 1e-3)
        nt.links.new(attr.outputs["Color"], ao.inputs["Color"])

        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        _find_socket(mix_ao.inputs, "Factor", "VALUE").default_value = 0.35
        nt.links.new(attr.outputs["Color"], _find_socket(mix_ao.inputs, "A", "RGBA"))
        nt.links.new(ao.outputs["Color"], _find_socket(mix_ao.inputs, "B", "RGBA"))
        ao_col = _find_socket(mix_ao.outputs, "Result", "RGBA")

        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 0.96
        nt.links.new(ao_col, emit.inputs["Color"])

        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.72
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.16
        nt.links.new(ao_col, bsdf.inputs["Base Color"])

        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        # Higher blend favors vibrant crisp point RGB; lower blend leans toward lit BSDF shading.
        mix_sh.inputs["Fac"].default_value = float(np.clip(0.30 + 0.55 * blend, 0.0, 1.0))
        nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
        return mat

    def _build_gn_points(group_name: str, radius: float, material):
        ng = _replace_owned_node_group(group_name, group_name)
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gin = ng.nodes.new("NodeGroupInput")
        gout = ng.nodes.new("NodeGroupOutput")
        m2p = ng.nodes.new("GeometryNodeMeshToPoints")
        m2p.inputs["Radius"].default_value = float(radius)
        smat = ng.nodes.new("GeometryNodeSetMaterial")
        smat.inputs["Material"].default_value = material
        ng.links.new(gin.outputs["Geometry"], m2p.inputs["Mesh"])
        ng.links.new(m2p.outputs["Points"], smat.inputs["Geometry"])
        ng.links.new(smat.outputs["Geometry"], gout.inputs["Geometry"])
        return ng

    def _build_gn_voxels(group_name: str, cube_size: float, material):
        ng = _replace_owned_node_group(group_name, group_name)
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gin = ng.nodes.new("NodeGroupInput")
        gout = ng.nodes.new("NodeGroupOutput")
        cube = ng.nodes.new("GeometryNodeMeshCube")
        cube.inputs["Size"].default_value = (cube_size, cube_size, cube_size)
        iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
        smat = ng.nodes.new("GeometryNodeSetMaterial")
        smat.inputs["Material"].default_value = material
        ng.links.new(gin.outputs["Geometry"], iop.inputs["Points"])
        ng.links.new(cube.outputs["Mesh"], iop.inputs["Instance"])
        ng.links.new(iop.outputs["Instances"], smat.inputs["Geometry"])
        ng.links.new(smat.outputs["Geometry"], gout.inputs["Geometry"])
        return ng

    def _build_gn_volume_mesh(
        group_name: str,
        voxel_size: float,
        point_radius: float,
        material,
    ):
        """Blender-native Points-to-Volume -> Volume-to-Mesh with nearest-point RGB transfer."""
        ng = _replace_owned_node_group(group_name, group_name)
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gin = ng.nodes.new("NodeGroupInput")
        gout = ng.nodes.new("NodeGroupOutput")

        m2p = ng.nodes.new("GeometryNodeMeshToPoints")
        ptv = ng.nodes.new("GeometryNodePointsToVolume")
        ptv.inputs["Resolution Mode"].default_value = "Size"
        ptv.inputs["Voxel Size"].default_value = float(voxel_size)
        ptv.inputs["Radius"].default_value = float(point_radius)
        ptv.inputs["Density"].default_value = 1.0

        vtm = ng.nodes.new("GeometryNodeVolumeToMesh")
        vtm.inputs["Threshold"].default_value = 0.12
        vtm.inputs["Adaptivity"].default_value = 0.04

        sn = ng.nodes.new("GeometryNodeSampleNearest")
        sn.domain = "POINT"
        ina = ng.nodes.new("GeometryNodeInputNamedAttribute")
        ina.data_type = "FLOAT_COLOR"
        ina.inputs["Name"].default_value = "Col"
        si = ng.nodes.new("GeometryNodeSampleIndex")
        si.data_type = "FLOAT_COLOR"
        si.domain = "POINT"
        sna = ng.nodes.new("GeometryNodeStoreNamedAttribute")
        sna.data_type = "FLOAT_COLOR"
        sna.domain = "POINT"
        sna.inputs["Name"].default_value = "Col"

        smooth = ng.nodes.new("GeometryNodeSetShadeSmooth")
        smooth.inputs["Shade Smooth"].default_value = True
        smat = ng.nodes.new("GeometryNodeSetMaterial")
        smat.inputs["Material"].default_value = material

        ng.links.new(gin.outputs["Geometry"], m2p.inputs["Mesh"])
        ng.links.new(m2p.outputs["Points"], ptv.inputs["Points"])
        ng.links.new(ptv.outputs["Volume"], vtm.inputs["Volume"])
        ng.links.new(gin.outputs["Geometry"], sn.inputs["Geometry"])
        ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
        ng.links.new(ina.outputs["Attribute"], si.inputs["Value"])
        ng.links.new(sn.outputs["Index"], si.inputs["Index"])
        ng.links.new(vtm.outputs["Mesh"], sna.inputs["Geometry"])
        ng.links.new(si.outputs["Value"], sna.inputs["Value"])
        ng.links.new(sna.outputs["Geometry"], smooth.inputs["Geometry"])
        ng.links.new(smooth.outputs["Geometry"], smat.inputs["Geometry"])
        ng.links.new(smat.outputs["Geometry"], gout.inputs["Geometry"])
        return ng

    def _compute_camera_matrix(cam_pos: np.ndarray, target: np.ndarray) -> Any:
        """Compute right-handed Blender camera world matrix looking from cam_pos toward target (Z-up)."""
        pos = Vector((float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])))
        tgt = Vector((float(target[0]), float(target[1]), float(target[2])))
        forward = (tgt - pos).normalized()
        world_up = Vector((0.0, 0.0, 1.0))
        right = forward.cross(world_up)
        if right.length < 1e-6:
            right = Vector((1.0, 0.0, 0.0))
        else:
            right.normalize()
        up = right.cross(forward).normalized()
        rot = Matrix(
            (
                (right.x, up.x, -forward.x, pos.x),
                (right.y, up.y, -forward.y, pos.y),
                (right.z, up.z, -forward.z, pos.z),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        return rot

    class _SceneRuntimeState:
        """Holds loaded point cloud, cutaway structural model, and live camera-watcher state."""

        def __init__(self) -> None:
            self.reset()

        def reset(self) -> None:
            self.loaded: bool = False
            self.ply_path: Path | None = None
            self.orig_points: np.ndarray = np.empty((0, 3), dtype=np.float64)
            self.orig_colors_srgb: np.ndarray = np.empty((0, 3), dtype=np.uint8)
            self.orig_colors_lin_rgba: np.ndarray = np.empty((0, 4), dtype=np.float32)
            self.points: np.ndarray = np.empty((0, 3), dtype=np.float64)
            self.colors_srgb: np.ndarray = np.empty((0, 3), dtype=np.uint8)
            self.colors_lin_rgba: np.ndarray = np.empty((0, 4), dtype=np.float32)
            self.deleted_mask: np.ndarray = np.empty((0,), dtype=bool)
            self.points_revision: int = 0
            self.displayed_pids: np.ndarray = np.empty((0,), dtype=np.int32)
            self.displayed_point_coords_f32: np.ndarray = np.empty((0, 3), dtype=np.float32)
            self.displayed_billboard_centers_f64: np.ndarray = np.empty((0, 3), dtype=np.float64)
            self.displayed_hybrid_base_pids: np.ndarray = np.empty((0,), dtype=np.int32)
            self.displayed_hybrid_base_coords_f32: np.ndarray = np.empty((0, 3), dtype=np.float32)
            self.displayed_voxel_point_pids: np.ndarray = np.empty((0,), dtype=np.int32)
            self.displayed_voxel_bounds: np.ndarray = np.zeros((1,), dtype=np.int64)
            self.displayed_voxel_centers_f32: np.ndarray = np.empty((0, 3), dtype=np.float32)
            self.displayed_voxel_centers_f64: np.ndarray = np.empty((0, 3), dtype=np.float64)
            self.displayed_voxel_count: int = 0
            self.center: np.ndarray = np.zeros(3, dtype=np.float64)
            self.extent: float = 1.0
            self.diag_length: float = 1.0
            self.half_frame: float = 1.0
            self.cutaway: pv_renderer.CutawayModel | None = None
            self.cutaway_attempted: bool = False
            self.cutaway_warning: str = ""
            self.cutaway_params: tuple[float, float, bool, int] = (0.02, 0.12, True, 0)
            self.mesh_method: str = "blender_volume"
            self.mesh_voxel_size: float = 0.0
            self.open3d_python: str = ""
            self.camera_projection: str = "ortho"
            self.fov: float = 40.0
            self.engine: str = "auto"
            self.samples: int = 0
            self.palette_size_explicit: bool = False
            self.target_offset: np.ndarray = np.zeros(3, dtype=np.float64)
            self.target_rotation: np.ndarray = np.zeros(3, dtype=np.float64)
            self.target_scale: np.ndarray = np.ones(3, dtype=np.float64)
            self.last_applied_transform: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None = None
            self.initial_azimuth: float = 45.0
            self.initial_elevation: float = ISOMETRIC_ELEVATION
            self.initial_margin: float = 1.10
            self.angles: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
            self.output_dir: Path = DEFAULT_OUTPUT_DIR
            self.session_id: str = ""
            self.owned_scene_uid: str = ""
            self.owned_scene_ptr: int = 0
            self.model_generation: int = 0
            self.last_cam_dir: np.ndarray | None = None
            self.last_update_time: float = 0.0
            self.last_geo_signature: tuple[Any, ...] | None = None
            self.pending_timer_token: tuple[str, str, int] | None = None
            self.trailing_timer_scheduled: bool = False
            self.is_updating: bool = False
            self.last_kept_count: int = 0

    STATE = _SceneRuntimeState()

    def _resolve_engine(requested: str, background: bool) -> str:
        if requested != "auto":
            return requested
        # In headless background mode, Cycles CPU is deterministic, fast, and needs no EGL/GPU.
        # In interactive GUI mode, EEVEE offers real-time viewport responsiveness.
        return "CYCLES" if background else "BLENDER_EEVEE"

    def _configure_render_settings(
        scene,
        mode: str,
        resolution: int,
        pixel_size: int,
        engine_pref: str,
        samples_override: int,
        background: bool,
    ) -> tuple[int, bool]:
        """Configure Blender 5.3.1 render settings and return (render_res, direct_grid_render)."""
        direct_grid = mode == "pixel"
        render_res = max(2, int(round(resolution / max(1, pixel_size)))) if direct_grid else resolution

        engine = _resolve_engine(engine_pref, background)
        scene.render.engine = engine
        scene.render.resolution_x = render_res
        scene.render.resolution_y = render_res
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"
        scene.render.use_persistent_data = False
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0

        # Anti-aliasing filter: crisp box filter in pixel mode to prevent alpha bleed.
        scene.render.filter_size = 0.01 if direct_grid else 1.25

        if engine == "CYCLES":
            scene.cycles.device = "CPU"
            scene.cycles.use_denoising = False
            scene.cycles.use_adaptive_sampling = False
            scene.cycles.max_bounces = 2
            scene.cycles.diffuse_bounces = 1
            scene.cycles.glossy_bounces = 1
            scene.cycles.transmission_bounces = 0
            scene.cycles.volume_bounces = 0
            scene.cycles.transparent_max_bounces = 4
            if direct_grid:
                scene.cycles.samples = 1
                scene.cycles.pixel_filter_type = "BOX"
                scene.cycles.filter_width = 0.01
            else:
                if samples_override > 0:
                    scene.cycles.samples = samples_override
                elif mode == "default":
                    scene.cycles.samples = 4
                elif mode in ("voxel", "mesh"):
                    scene.cycles.samples = 16
                else:  # hybrid
                    scene.cycles.samples = 20
                scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
                scene.cycles.filter_width = 1.25
        elif engine == "BLENDER_EEVEE":
            if direct_grid:
                scene.eevee.taa_render_samples = 1
            else:
                if samples_override > 0:
                    scene.eevee.taa_render_samples = samples_override
                elif mode == "default":
                    scene.eevee.taa_render_samples = 4
                else:
                    scene.eevee.taa_render_samples = 16
        elif engine == "BLENDER_WORKBENCH":
            scene.display.shading.color_type = "VERTEX"
            scene.display.shading.light = "FLAT" if mode in ("default", "pixel") else "STUDIO"

        return render_res, direct_grid

    def _setup_world_and_lights(scene, azimuth_deg: float, elevation_deg: float) -> None:
        """Configure neutral ambient World fill + camera-relative isometric key/fill sun lights."""
        scene_uid = str(scene.get(SCENE_UID_PROP, ""))
        world = scene.world
        # Only reuse scene.world in place if it is owned and not shared with any other scene.
        if not (_is_owned(world) and world.get(ROLE_PROP) == "world" and world.users <= 1):
            world = None
            for w in bpy.data.worlds:
                if (
                    w.users == 0
                    and _is_owned(w)
                    and w.get(ROLE_PROP) == "world"
                    and (not scene_uid or w.get(SCENE_UID_PROP) == scene_uid)
                ):
                    world = w
                    break
            if world is None:
                world = _mark_owned(bpy.data.worlds.new("PixelScenario_World"), role="world", scene_uid=scene_uid)
            scene.world = world
        w_nt = _ensure_mat_tree(world)
        w_nt.nodes.clear()
        w_out = w_nt.nodes.new("ShaderNodeOutputWorld")
        w_bg = w_nt.nodes.new("ShaderNodeBackground")
        w_bg.inputs["Color"].default_value = (0.48, 0.50, 0.54, 1.0)
        w_bg.inputs["Strength"].default_value = 0.85
        w_nt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

        rig_col = _ensure_collection(scene, "rig_collection", "PixelScenario_Rig")

        def _ensure_sun(
            role: str,
            display_name: str,
            energy: float,
            color: tuple[float, float, float],
            angle_deg: float,
            az: float,
            el: float,
        ):
            obj = None
            for existing in rig_col.objects:
                if (
                    _is_owned(existing)
                    and existing.get(ROLE_PROP) == role
                    and existing.type == "LIGHT"
                    and len(existing.users_scene) <= 1
                ):
                    obj = existing
                    break
            if obj is None:
                for existing in scene.objects:
                    if (
                        _is_owned(existing)
                        and existing.get(ROLE_PROP) == role
                        and existing.type == "LIGHT"
                        and len(existing.users_scene) <= 1
                    ):
                        obj = existing
                        break
            if obj is None:
                ldata = None
                for ld in bpy.data.lights:
                    if (
                        _is_owned(ld)
                        and ld.get(ROLE_PROP) == role
                        and ld.users == 0
                        and (not scene_uid or ld.get(SCENE_UID_PROP) == scene_uid)
                    ):
                        ldata = ld
                        break
                if ldata is None:
                    ldata = _mark_owned(
                        bpy.data.lights.new(name=display_name, type="SUN"), role=role, scene_uid=scene_uid
                    )
                obj = _mark_owned(bpy.data.objects.new(display_name, ldata), role=role, scene_uid=scene_uid)
            elif not _is_owned(obj.data) or obj.data.users > 1:
                ldata = _mark_owned(
                    bpy.data.lights.new(name=display_name, type="SUN"), role=role, scene_uid=scene_uid
                )
                obj.data = ldata
            if obj not in tuple(rig_col.objects):
                rig_col.objects.link(obj)
            obj.data.energy = energy
            obj.data.color = color
            obj.data.angle = math.radians(angle_deg)
            ldir = np.asarray(pv_renderer.camera_direction_from_angles(az, el), dtype=np.float64)
            obj.matrix_world = _compute_camera_matrix(STATE.center + ldir * 10.0, STATE.center)
            return obj

        _ensure_sun("key_sun", "PixelScenario_KeySun", 2.4, (1.0, 0.985, 0.96), 8.0, azimuth_deg + 24.0, max(elevation_deg + 20.0, 52.0))
        _ensure_sun("fill_sun", "PixelScenario_FillSun", 0.75, (0.88, 0.94, 1.0), 22.0, azimuth_deg - 72.0, 26.0)

    def _ensure_camera(scene):
        scene_uid = str(scene.get(SCENE_UID_PROP, ""))
        rig_col = _ensure_collection(scene, "rig_collection", "PixelScenario_Rig")
        cam_obj = None
        for existing in rig_col.objects:
            if (
                _is_owned(existing)
                and existing.get(ROLE_PROP) == "camera"
                and existing.type == "CAMERA"
                and len(existing.users_scene) <= 1
            ):
                cam_obj = existing
                break
        if cam_obj is None:
            for existing in scene.objects:
                if (
                    _is_owned(existing)
                    and existing.get(ROLE_PROP) == "camera"
                    and existing.type == "CAMERA"
                    and len(existing.users_scene) <= 1
                ):
                    cam_obj = existing
                    break
        if cam_obj is None:
            cam_data = None
            for cd in bpy.data.cameras:
                if (
                    _is_owned(cd)
                    and cd.get(ROLE_PROP) == "camera"
                    and cd.users == 0
                    and (not scene_uid or cd.get(SCENE_UID_PROP) == scene_uid)
                ):
                    cam_data = cd
                    break
            if cam_data is None:
                cam_data = _mark_owned(
                    bpy.data.cameras.new("PixelScenario_Camera"), role="camera", scene_uid=scene_uid
                )
            cam_obj = _mark_owned(
                bpy.data.objects.new("PixelScenario_Camera", cam_data), role="camera", scene_uid=scene_uid
            )
        elif not _is_owned(cam_obj.data) or cam_obj.data.users > 1:
            cam_obj.data = _mark_owned(
                bpy.data.cameras.new("PixelScenario_Camera"), role="camera", scene_uid=scene_uid
            )
        if cam_obj not in tuple(rig_col.objects):
            rig_col.objects.link(cam_obj)
        scene.camera = cam_obj
        return cam_obj

    def _compute_half_frame(
        points: np.ndarray,
        center: np.ndarray,
        azimuth: float,
        elevation: float,
        angles: Sequence[float],
    ) -> float:
        rel = points - center
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        half = 0.0
        for ang in angles:
            az = (azimuth % 360.0 + ang % 360.0) % 360.0
            d = np.asarray(pv_renderer.camera_direction_from_angles(az, elevation), dtype=np.float64)
            right = np.cross(world_up, d)
            rn = float(np.linalg.norm(right))
            right = right / rn if rn > 1e-9 else np.array([1.0, 0.0, 0.0])
            up = np.cross(d, right)
            half = max(half, float(np.abs(rel @ right).max()), float(np.abs(rel @ up).max()))
        return half or 1.0

    def _get_target_offset(props=None) -> np.ndarray:
        if props is not None and hasattr(props, "target_offset"):
            return np.array(
                [float(props.target_offset[0]), float(props.target_offset[1]), float(props.target_offset[2])],
                dtype=np.float64,
            )
        return np.asarray(STATE.target_offset, dtype=np.float64).copy()

    def _get_target_rotation(props=None) -> np.ndarray:
        if props is not None and hasattr(props, "target_rotation"):
            return np.array(
                [float(props.target_rotation[0]), float(props.target_rotation[1]), float(props.target_rotation[2])],
                dtype=np.float64,
            )
        return np.asarray(STATE.target_rotation, dtype=np.float64).copy()

    def _get_target_scale(props=None) -> np.ndarray:
        if props is not None and hasattr(props, "target_scale"):
            return np.array(
                [float(props.target_scale[0]), float(props.target_scale[1]), float(props.target_scale[2])],
                dtype=np.float64,
            )
        return np.asarray(STATE.target_scale, dtype=np.float64).copy()

    def _target_world_matrix(
        offset: np.ndarray,
        rotation: np.ndarray,
        scale: np.ndarray,
    ):
        mat_t = Matrix.Translation(Vector((float(offset[0]), float(offset[1]), float(offset[2]))))
        mat_r = Euler((float(rotation[0]), float(rotation[1]), float(rotation[2])), "XYZ").to_matrix().to_4x4()
        mat_s = Matrix.Diagonal((float(scale[0]), float(scale[1]), float(scale[2]), 1.0))
        return mat_t @ mat_r @ mat_s

    def _is_identity_transform(
        offset: np.ndarray,
        rotation: np.ndarray,
        scale: np.ndarray,
    ) -> bool:
        return (
            bool(np.all(offset == 0.0))
            and bool(np.all(rotation == 0.0))
            and bool(np.all(scale == 1.0))
        )

    def _default_export_ply_path(ply_path: Path | None) -> str:
        if ply_path is not None:
            return str(ply_path.parent / f"{ply_path.stem}_edited.ply")
        return str(DEFAULT_OUTPUT_DIR / "edited_point_cloud.ply")

    def _camera_local_direction(
        cam_pos: np.ndarray,
        offset: np.ndarray,
        rotation: np.ndarray,
        scale: np.ndarray,
        fallback: np.ndarray,
    ) -> np.ndarray:
        """Transform world camera position into the point cloud's local frame (accounting for T/R/S)."""
        mat = _target_world_matrix(offset, rotation, scale)
        cam_vec = Vector((float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])))
        center_vec = Vector((float(STATE.center[0]), float(STATE.center[1]), float(STATE.center[2])))
        try:
            inv_mat = mat.inverted()
            local_vec = (inv_mat @ cam_vec) - center_vec
        except ValueError:
            local_vec = cam_vec - (mat @ center_vec)
        if local_vec.length > 1e-6:
            arr = np.array([local_vec.x, local_vec.y, local_vec.z], dtype=np.float64)
            return arr / float(np.linalg.norm(arr))
        fb = np.asarray(fallback, dtype=np.float64)
        fn = float(np.linalg.norm(fb))
        return (fb / fn) if fn > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _apply_target_transform_to_geometry(
        scene,
        offset: np.ndarray,
        rotation: np.ndarray | None = None,
        scale: np.ndarray | None = None,
    ) -> None:
        """Apply target location/rotation/scale to all owned geometry objects in PixelScenario_Geometry."""
        rot = np.asarray(rotation if rotation is not None else STATE.target_rotation, dtype=np.float64)
        scl = np.asarray(scale if scale is not None else STATE.target_scale, dtype=np.float64)
        loc_t = (float(offset[0]), float(offset[1]), float(offset[2]))
        rot_t = (float(rot[0]), float(rot[1]), float(rot[2]))
        scl_t = (float(scl[0]), float(scl[1]), float(scl[2]))

        geo_col = _ensure_collection(scene, "geometry_collection", "PixelScenario_Geometry")
        loc_v = Vector(loc_t)
        rot_e = Euler(rot_t, "XYZ")
        scl_v = Vector(scl_t)
        applied_ref = (
            (float(loc_v.x), float(loc_v.y), float(loc_v.z)),
            (float(rot_e.x), float(rot_e.y), float(rot_e.z)),
            (float(scl_v.x), float(scl_v.y), float(scl_v.z)),
        )
        for obj in geo_col.objects:
            if _is_owned(obj) and obj.get(ROLE_PROP) == "geometry":
                obj.location = loc_v
                obj.rotation_mode = "XYZ"
                obj.rotation_euler = rot_e
                obj.scale = scl_v
                applied_ref = (
                    (float(obj.location.x), float(obj.location.y), float(obj.location.z)),
                    (float(obj.rotation_euler.x), float(obj.rotation_euler.y), float(obj.rotation_euler.z)),
                    (float(obj.scale.x), float(obj.scale.y), float(obj.scale.z)),
                )
        STATE.last_applied_transform = applied_ref

        cam = scene.camera
        if cam is not None and cam.data is not None:
            dist = float((cam.matrix_world.translation - Vector(tuple(float(x) for x in STATE.center))).length)
            max_scale = max(abs(scl_t[0]), abs(scl_t[1]), abs(scl_t[2]), 1.0)
            needed_end = dist + 4.0 * STATE.diag_length * max_scale + float(np.linalg.norm(offset)) + 10.0
            if cam.data.clip_end < needed_end:
                cam.data.clip_end = needed_end

    def _has_unsynced_blender_transform(scene) -> bool:
        """Read-only check for manual G/R/S transform edits on owned geometry objects."""
        if not _is_active_owned_scene(scene):
            return False
        ref = STATE.last_applied_transform
        if ref is None:
            return False
        geo_col = _ensure_collection(scene, "geometry_collection", "PixelScenario_Geometry")
        for obj in geo_col.objects:
            if not (_is_owned(obj) and obj.get(ROLE_PROP) == "geometry"):
                continue
            cur = (
                (float(obj.location.x), float(obj.location.y), float(obj.location.z)),
                (float(obj.rotation_euler.x), float(obj.rotation_euler.y), float(obj.rotation_euler.z)),
                (float(obj.scale.x), float(obj.scale.y), float(obj.scale.z)),
            )
            if cur != ref:
                return True
        return False

    def _sync_transform_from_blender(scene) -> bool:
        """Capture any manual G/R/S transform edits made directly on geometry objects in Blender."""
        if not _is_active_owned_scene(scene):
            return False
        geo_col = _ensure_collection(scene, "geometry_collection", "PixelScenario_Geometry")
        geo_objs = [o for o in geo_col.objects if _is_owned(o) and o.get(ROLE_PROP) == "geometry"]
        if not geo_objs:
            return False

        ref = STATE.last_applied_transform
        changed_obj = None
        for obj in geo_objs:
            cur = (
                (float(obj.location.x), float(obj.location.y), float(obj.location.z)),
                (float(obj.rotation_euler.x), float(obj.rotation_euler.y), float(obj.rotation_euler.z)),
                (float(obj.scale.x), float(obj.scale.y), float(obj.scale.z)),
            )
            if ref is None:
                continue
            if cur != ref:
                changed_obj = (obj, cur)
                break

        if changed_obj is None:
            return False

        _, (loc_t, rot_t, scl_t) = changed_obj
        STATE.target_offset = np.array(loc_t, dtype=np.float64)
        STATE.target_rotation = np.array(rot_t, dtype=np.float64)
        STATE.target_scale = np.array(scl_t, dtype=np.float64)

        prev_updating = STATE.is_updating
        STATE.is_updating = True
        try:
            props = getattr(scene, "pixel_scenario", None)
            if props is not None:
                props.target_offset = loc_t
                props.target_rotation = rot_t
                props.target_scale = scl_t
            _apply_target_transform_to_geometry(
                scene, STATE.target_offset, STATE.target_rotation, STATE.target_scale
            )
        finally:
            STATE.is_updating = prev_updating
        return True

    def _sync_user_edits_from_scene(scene, exit_edit_mode: bool = False) -> bool:
        """Preserve user manual point/voxel deletions, vertex moves, and G/R/S transforms from Blender.

        Returns True if any points were newly deleted or had their coordinates modified.
        """
        if not _is_active_owned_scene(scene) or len(STATE.orig_points) == 0:
            return False
        geo_col = _ensure_collection(scene, "geometry_collection", "PixelScenario_Geometry")
        geo_objs = [o for o in geo_col.objects if _is_owned(o) and o.get(ROLE_PROP) == "geometry"]
        if not geo_objs:
            return False

        # Flush any pending Edit Mode edits into Mesh data before inspecting/rebuilding.
        in_edit_owned = any(getattr(obj, "mode", "OBJECT") == "EDIT" for obj in geo_objs)
        if in_edit_owned:
            for obj in geo_objs:
                if getattr(obj, "mode", "OBJECT") == "EDIT":
                    try:
                        obj.update_from_editmode()
                    except Exception:
                        pass
            if exit_edit_mode:
                try:
                    if getattr(bpy.context, "mode", "OBJECT") != "OBJECT":
                        bpy.ops.object.mode_set(mode="OBJECT")
                except Exception:
                    pass
                view_layer = getattr(bpy.context, "view_layer", None)
                for obj in geo_objs:
                    if getattr(obj, "mode", "OBJECT") == "EDIT":
                        try:
                            if hasattr(bpy.context, "temp_override"):
                                with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
                                    bpy.ops.object.mode_set(mode="OBJECT")
                            elif view_layer is not None:
                                prev_act = view_layer.objects.active
                                view_layer.objects.active = obj
                                try:
                                    bpy.ops.object.mode_set(mode="OBJECT")
                                finally:
                                    view_layer.objects.active = prev_act
                        except Exception:
                            pass

        # 1. Preserve manual object position, rotation, and scale.
        _sync_transform_from_blender(scene)

        # 2. Preserve manual point/voxel deletions and vertex position edits across all layers.
        # Keep detail-layer and base-layer displacements separate so shared multi-object Edit Mode
        # gestures apply once per PID (preferring detail layer when both move the same PID).
        n_total = len(STATE.orig_points)
        if len(STATE.deleted_mask) != n_total:
            STATE.deleted_mask = np.zeros(n_total, dtype=bool)
        deleted_any = np.zeros(n_total, dtype=bool)
        detail_deltas = np.zeros((n_total, 3), dtype=np.float64)
        detail_moved = np.zeros(n_total, dtype=bool)
        base_deltas = np.zeros((n_total, 3), dtype=np.float64)
        base_moved = np.zeros(n_total, dtype=bool)

        for obj in geo_objs:
            if getattr(obj, "mode", "OBJECT") == "EDIT":
                # In Blender, mesh.attributes.data is unavailable while an object remains in EDIT mode.
                continue
            mesh = getattr(obj, "data", None)
            if mesh is None or not isinstance(mesh, bpy.types.Mesh):
                continue
            kind = str(obj.get(GEO_KIND_PROP, ""))

            if kind in ("points", "volume_mesh", "hybrid_base_mesh") and PID_ATTR in mesh.attributes:
                is_base_layer = kind == "hybrid_base_mesh"
                if is_base_layer:
                    was_shown = STATE.displayed_hybrid_base_pids
                    baseline_f32 = STATE.displayed_hybrid_base_coords_f32
                else:
                    was_shown = STATE.displayed_pids
                    baseline_f32 = STATE.displayed_point_coords_f32
                if len(was_shown) == 0:
                    continue
                n_verts = len(mesh.vertices)
                attr = mesh.attributes[PID_ATTR]
                if len(attr.data) != n_verts:
                    continue
                pids = np.empty(n_verts, dtype=np.int32)
                if n_verts > 0:
                    attr.data.foreach_get("value", pids)
                valid = (pids >= 0) & (pids < n_total)
                surviving = pids[valid]
                present = np.zeros(n_total, dtype=bool)
                if len(surviving) > 0:
                    present[surviving] = True
                deleted_now = was_shown[~present[was_shown]]
                if len(deleted_now) > 0:
                    deleted_any[deleted_now] = True
                if len(surviving) > 0 and len(baseline_f32) == len(was_shown):
                    pid_to_row = np.full(n_total, -1, dtype=np.int32)
                    pid_to_row[was_shown] = np.arange(len(was_shown), dtype=np.int32)
                    rows = pid_to_row[surviving]
                    in_base = rows >= 0
                    if bool(in_base.any()):
                        co = np.empty(n_verts * 3, dtype=np.float32)
                        mesh.vertices.foreach_get("co", co)
                        co_in = co.reshape((-1, 3))[valid][in_base]
                        rows_in = rows[in_base]
                        surviving_in = surviving[in_base]
                        ref_f32 = baseline_f32[rows_in]
                        moved_mask = np.any(co_in != ref_f32, axis=1)
                        if bool(moved_mask.any()):
                            m_pids = surviving_in[moved_mask]
                            m_rows = rows_in[moved_mask]
                            m_co = co_in[moved_mask]
                            m_deltas = m_co.astype(np.float64) - ref_f32[moved_mask].astype(np.float64)
                            if len(m_pids) > 1:
                                _, uniq_idx = np.unique(m_pids[::-1], return_index=True)
                                if len(uniq_idx) < len(m_pids):
                                    keep = len(m_pids) - 1 - uniq_idx
                                    m_pids = m_pids[keep]
                                    m_rows = m_rows[keep]
                                    m_co = m_co[keep]
                                    m_deltas = m_deltas[keep]
                            if is_base_layer:
                                base_deltas[m_pids] = m_deltas
                                base_moved[m_pids] = True
                            else:
                                detail_deltas[m_pids] = m_deltas
                                detail_moved[m_pids] = True
                            baseline_f32[m_rows] = m_co

            elif kind == "billboards" and PID_ATTR in mesh.attributes and len(STATE.displayed_pids) > 0:
                n_verts = len(mesh.vertices)
                attr = mesh.attributes[PID_ATTR]
                if len(attr.data) != n_verts:
                    continue
                pids = np.empty(n_verts, dtype=np.int32)
                if n_verts > 0:
                    attr.data.foreach_get("value", pids)
                valid = (pids >= 0) & (pids < n_total)
                counts = np.bincount(pids[valid], minlength=n_total) if valid.any() else np.zeros(n_total, dtype=np.int64)
                was_shown = STATE.displayed_pids
                deleted_now = was_shown[counts[was_shown] < 4]
                if len(deleted_now) > 0:
                    deleted_any[deleted_now] = True
                surviving_rows = np.flatnonzero(counts[was_shown] == 4)
                if (
                    len(surviving_rows) > 0
                    and valid.any()
                    and len(STATE.displayed_billboard_centers_f64) == len(was_shown)
                ):
                    surviving_pids = was_shown[surviving_rows]
                    co = np.empty(n_verts * 3, dtype=np.float32)
                    mesh.vertices.foreach_get("co", co)
                    co_valid = co.reshape((-1, 3))[valid].astype(np.float64)
                    valid_pids = pids[valid]
                    sum_x = np.bincount(valid_pids, weights=co_valid[:, 0], minlength=n_total)
                    sum_y = np.bincount(valid_pids, weights=co_valid[:, 1], minlength=n_total)
                    sum_z = np.bincount(valid_pids, weights=co_valid[:, 2], minlength=n_total)
                    cur_centers = np.column_stack(
                        (sum_x[surviving_pids], sum_y[surviving_pids], sum_z[surviving_pids])
                    ) / 4.0
                    ref_centers = STATE.displayed_billboard_centers_f64[surviving_rows]
                    deltas = cur_centers - ref_centers
                    tol = np.maximum(1e-7, 1e-10 * np.abs(ref_centers))
                    moved_idx = np.flatnonzero(np.any(np.abs(deltas) > tol, axis=1))
                    if len(moved_idx) > 0:
                        m_pids = surviving_pids[moved_idx]
                        m_rows = surviving_rows[moved_idx]
                        detail_deltas[m_pids] = deltas[moved_idx]
                        detail_moved[m_pids] = True
                        STATE.displayed_billboard_centers_f64[m_rows] = cur_centers[moved_idx]

            elif kind in ("voxels", "voxel_cubes") and VID_ATTR in mesh.attributes and STATE.displayed_voxel_count > 0:
                n_verts = len(mesh.vertices)
                attr = mesh.attributes[VID_ATTR]
                if len(attr.data) != n_verts:
                    continue
                vids = np.empty(n_verts, dtype=np.int32)
                if n_verts > 0:
                    attr.data.foreach_get("value", vids)
                n_vox = STATE.displayed_voxel_count
                valid = (vids >= 0) & (vids < n_vox)
                counts = np.bincount(vids[valid], minlength=n_vox) if valid.any() else np.zeros(n_vox, dtype=np.int64)
                expected_v = 8 if kind == "voxel_cubes" else 1
                bounds = STATE.displayed_voxel_bounds
                v_pids = STATE.displayed_voxel_point_pids
                deleted_voxels = np.flatnonzero(counts < expected_v)
                if len(deleted_voxels) > 0:
                    for vid in deleted_voxels:
                        slice_pids = v_pids[bounds[vid] : bounds[vid + 1]]
                        if len(slice_pids) > 0:
                            deleted_any[slice_pids] = True

                if expected_v == 1:
                    if valid.any() and len(STATE.displayed_voxel_centers_f32) == n_vox:
                        co = np.empty(n_verts * 3, dtype=np.float32)
                        mesh.vertices.foreach_get("co", co)
                        co_valid_f32 = co.reshape((-1, 3))[valid]
                        valid_vids = vids[valid]
                        keep_v = counts[valid_vids] == 1
                        if bool(keep_v.any()):
                            s_vids = valid_vids[keep_v]
                            s_co_f32 = co_valid_f32[keep_v]
                            ref_f32 = STATE.displayed_voxel_centers_f32[s_vids]
                            moved_mask = np.any(s_co_f32 != ref_f32, axis=1)
                            if bool(moved_mask.any()):
                                for vid, new_co, old_co in zip(
                                    s_vids[moved_mask], s_co_f32[moved_mask], ref_f32[moved_mask]
                                ):
                                    vid_i = int(vid)
                                    delta = new_co.astype(np.float64) - old_co.astype(np.float64)
                                    slice_pids = v_pids[bounds[vid_i] : bounds[vid_i + 1]]
                                    if len(slice_pids) > 0:
                                        base_deltas[slice_pids] = delta
                                        base_moved[slice_pids] = True
                                    STATE.displayed_voxel_centers_f32[vid_i] = new_co
                else:
                    surviving_vids = np.flatnonzero(counts == expected_v)
                    if (
                        len(surviving_vids) > 0
                        and valid.any()
                        and len(STATE.displayed_voxel_centers_f64) == n_vox
                    ):
                        co = np.empty(n_verts * 3, dtype=np.float32)
                        mesh.vertices.foreach_get("co", co)
                        co_valid = co.reshape((-1, 3))[valid].astype(np.float64)
                        valid_vids = vids[valid]
                        sum_x = np.bincount(valid_vids, weights=co_valid[:, 0], minlength=n_vox)
                        sum_y = np.bincount(valid_vids, weights=co_valid[:, 1], minlength=n_vox)
                        sum_z = np.bincount(valid_vids, weights=co_valid[:, 2], minlength=n_vox)
                        cur_centers = np.column_stack(
                            (sum_x[surviving_vids], sum_y[surviving_vids], sum_z[surviving_vids])
                        ) / float(expected_v)
                        ref_centers = STATE.displayed_voxel_centers_f64[surviving_vids]
                        deltas = cur_centers - ref_centers
                        tol = np.maximum(1e-7, 1e-10 * np.abs(ref_centers))
                        moved_v = np.flatnonzero(np.any(np.abs(deltas) > tol, axis=1))
                        if len(moved_v) > 0:
                            for idx in moved_v:
                                vid = int(surviving_vids[idx])
                                delta = deltas[idx]
                                slice_pids = v_pids[bounds[vid] : bounds[vid + 1]]
                                if len(slice_pids) > 0:
                                    base_deltas[slice_pids] = delta
                                    base_moved[slice_pids] = True
                                STATE.displayed_voxel_centers_f64[vid] = cur_centers[idx]

        points_changed = False
        newly_deleted = deleted_any & (~STATE.deleted_mask)
        if bool(newly_deleted.any()):
            STATE.deleted_mask[newly_deleted] = True
            points_changed = True
        moved_any = detail_moved | base_moved
        if bool(moved_any.any()):
            only_base = base_moved & (~detail_moved)
            if bool(only_base.any()):
                STATE.points[only_base] += base_deltas[only_base]
            if bool(detail_moved.any()):
                STATE.points[detail_moved] += detail_deltas[detail_moved]
            points_changed = True

        if points_changed:
            STATE.points_revision += 1
        return points_changed

    def _update_camera_transform(
        scene,
        azimuth_deg: float,
        elevation_deg: float,
        margin: float,
        mode: str,
        point_size: float,
        resolution: int,
        pixel_size: int,
        target_offset: np.ndarray | None = None,
        target_rotation: np.ndarray | None = None,
        target_scale: np.ndarray | None = None,
    ) -> tuple[Any, np.ndarray, float]:
        """Position and frame the active Blender camera; returns (cam_obj, local_cam_dir, ortho_scale)."""
        cam_obj = _ensure_camera(scene)
        cam_data = cam_obj.data
        direction = np.asarray(pv_renderer.camera_direction_from_angles(azimuth_deg, elevation_deg), dtype=np.float64)
        offset = np.asarray(target_offset if target_offset is not None else STATE.target_offset, dtype=np.float64)
        rot = np.asarray(target_rotation if target_rotation is not None else STATE.target_rotation, dtype=np.float64)
        scl = np.asarray(target_scale if target_scale is not None else STATE.target_scale, dtype=np.float64)

        render_res = max(2, int(round(resolution / max(1, pixel_size)))) if mode == "pixel" else resolution
        eff_pt = 0.0
        if mode in ("default", "pixel"):
            eff_pt = max(1.0, point_size * render_res / resolution) if mode == "pixel" else point_size
        scale = STATE.half_frame * margin / max(1.0 - eff_pt / max(render_res, 2), 0.25)
        ortho_scale = 2.0 * scale

        if STATE.camera_projection == "perspective":
            cam_data.type = "PERSP"
            cam_data.lens_unit = "FOV"
            cam_data.angle = math.radians(STATE.fov)
            dist = scale / max(math.tan(math.radians(STATE.fov) * 0.5), 1e-4) + 0.55 * STATE.diag_length
        else:
            cam_data.type = "ORTHO"
            cam_data.ortho_scale = float(ortho_scale)
            dist = max(2.5 * STATE.diag_length, 2.0)

        max_scale = max(abs(float(scl[0])), abs(float(scl[1])), abs(float(scl[2])), 1.0)
        offset_norm = float(np.linalg.norm(offset))
        cam_data.clip_start = (
            max(0.005, dist - 2.0 * STATE.diag_length * max_scale - offset_norm)
            if STATE.camera_projection == "perspective"
            else 0.01
        )
        cam_data.clip_end = dist + 4.0 * STATE.diag_length * max_scale + offset_norm + 10.0

        cam_pos = STATE.center + dist * direction
        cam_obj.matrix_world = _compute_camera_matrix(cam_pos, STATE.center)
        _setup_world_and_lights(scene, azimuth_deg, elevation_deg)

        local_dir = _camera_local_direction(cam_pos, offset, rot, scl, direction)
        return cam_obj, local_dir, ortho_scale

    def _ensure_cutaway_model(
        wall_margin: float,
        ceiling_cut: float,
        remove_floating: bool,
        force_redetect: bool = False,
    ) -> pv_renderer.CutawayModel | None:
        params = (
            round(wall_margin, 6),
            round(ceiling_cut, 6),
            bool(remove_floating),
            int(STATE.points_revision),
        )
        if not force_redetect and STATE.cutaway_attempted and STATE.cutaway_params == params:
            return STATE.cutaway

        STATE.cutaway_attempted = True
        STATE.cutaway_params = params
        STATE.cutaway_warning = ""

        n_total = len(STATE.points)
        if len(STATE.deleted_mask) != n_total:
            STATE.deleted_mask = np.zeros(n_total, dtype=bool)
        alive_pts = STATE.points[~STATE.deleted_mask]
        if len(alive_pts) == 0:
            STATE.cutaway = None
            STATE.cutaway_warning = "Nenhum ponto restante para detecção de paredes/teto."
            name = STATE.ply_path.name if STATE.ply_path else "cena"
            print(
                f"[Pixel Scenario] Aviso em {name}: {STATE.cutaway_warning}",
                file=sys.stderr,
                flush=True,
            )
            return None

        try:
            STATE.cutaway = pv_renderer.detect_cutaway(
                alive_pts,
                wall_margin=wall_margin,
                ceiling_cut=ceiling_cut,
                remove_floating=remove_floating,
            )
            print(
                f"[Pixel Scenario] Cutaway detectado ({len(alive_pts):,} pontos ativos): "
                f"{len(STATE.cutaway.walls)} paredes, "
                f"{len(STATE.cutaway.ceilings)} tetos, {len(STATE.cutaway.floors)} pisos.",
                flush=True,
            )
        except ValueError as err:
            STATE.cutaway = None
            STATE.cutaway_warning = str(err)
            name = STATE.ply_path.name if STATE.ply_path else "cena"
            print(f"[Pixel Scenario] Aviso em {name}: {err}; mantendo paredes intactas.", file=sys.stderr, flush=True)
        return STATE.cutaway

    def _rebuild_scene_geometry(
        scene,
        mode: str,
        direction: np.ndarray,
        ortho_scale: float,
        resolution: int,
        pixel_size: int,
        point_size: float,
        voxel_size: float | None,
        hybrid_base: str,
        hybrid_point_blend: float,
        auto_remove_walls: bool,
        wall_margin: float,
        ceiling_cut: float,
        remove_floating: bool,
        target_offset: np.ndarray | None = None,
        target_rotation: np.ndarray | None = None,
        target_scale: np.ndarray | None = None,
        sync_edits: bool = True,
        force_redetect_cutaway: bool = False,
    ) -> None:
        """Build or update Blender scene objects for the active mode while preserving user edits & transforms."""
        if sync_edits:
            _sync_user_edits_from_scene(scene, exit_edit_mode=True)

        geo_col = _ensure_collection(scene, "geometry_collection", "PixelScenario_Geometry")
        prev_geo_objs = {o for o in geo_col.objects if _is_owned(o) and o.get(ROLE_PROP) == "geometry"}
        view_layer = getattr(bpy.context, "view_layer", None)
        was_active_geo = (
            view_layer is not None
            and view_layer.objects.active in prev_geo_objs
        )
        was_selected_geo = any(o.select_get() for o in prev_geo_objs)

        STATE.is_updating = True
        try:
            n_total = len(STATE.points)
            if len(STATE.deleted_mask) != n_total:
                STATE.deleted_mask = np.zeros(n_total, dtype=bool)
            alive_pids = np.flatnonzero(~STATE.deleted_mask).astype(np.int32)
            pts = STATE.points[alive_pids]
            cols_srgb = STATE.colors_srgb[alive_pids]
            cols_lin = STATE.colors_lin_rgba[alive_pids]
            kept_pids = alive_pids

            if auto_remove_walls:
                cutaway = _ensure_cutaway_model(
                    wall_margin,
                    ceiling_cut,
                    remove_floating,
                    force_redetect=force_redetect_cutaway,
                )
                if cutaway is not None and len(pts) > 0:
                    try:
                        mask = compute_cutaway_mask(pts, direction, cutaway)
                        pts = pts[mask]
                        cols_srgb = cols_srgb[mask]
                        cols_lin = cols_lin[mask]
                        kept_pids = alive_pids[mask]
                    except ValueError as err:
                        print(f"[Pixel Scenario] Aviso cutaway nesta vista: {err}; mantendo pontos.", file=sys.stderr, flush=True)

            STATE.last_kept_count = len(pts)
            STATE.displayed_pids = np.empty((0,), dtype=np.int32)
            STATE.displayed_point_coords_f32 = np.empty((0, 3), dtype=np.float32)
            STATE.displayed_billboard_centers_f64 = np.empty((0, 3), dtype=np.float64)
            STATE.displayed_hybrid_base_pids = np.empty((0,), dtype=np.int32)
            STATE.displayed_hybrid_base_coords_f32 = np.empty((0, 3), dtype=np.float32)
            STATE.displayed_voxel_point_pids = np.empty((0,), dtype=np.int32)
            STATE.displayed_voxel_bounds = np.zeros((1,), dtype=np.int64)
            STATE.displayed_voxel_centers_f32 = np.empty((0, 3), dtype=np.float32)
            STATE.displayed_voxel_centers_f64 = np.empty((0, 3), dtype=np.float64)
            STATE.displayed_voxel_count = 0

            dir_arr = np.asarray(direction, dtype=np.float64)
            dn = float(np.linalg.norm(dir_arr))
            STATE.last_cam_dir = (dir_arr / dn) if dn > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            STATE.last_update_time = time.monotonic()

            _clear_collection(geo_col)
            scene_uid = str(scene.get(SCENE_UID_PROP, ""))

            render_res = max(2, int(round(resolution / max(1, pixel_size)))) if mode == "pixel" else resolution
            world_per_px = ortho_scale / max(render_res, 2)
            use_workbench = scene.render.engine == "BLENDER_WORKBENCH"
            STATE.last_geo_signature = (
                mode,
                scene.render.engine,
                int(resolution),
                int(pixel_size),
                round(float(point_size), 4),
                round(float(ortho_scale), 6),
                round(float(voxel_size or 0.0), 6),
                hybrid_base,
                round(float(hybrid_point_blend), 4),
                bool(auto_remove_walls),
                round(float(wall_margin), 6),
                round(float(ceiling_cut), 6),
                bool(remove_floating),
                int(STATE.points_revision),
                id(STATE.cutaway) if auto_remove_walls else 0,
            )

            primary_obj = None

            if mode in ("default", "pixel"):
                eff_pt_px = max(1.15, point_size * render_res / resolution) if mode == "pixel" else point_size
                radius = max(0.5 * eff_pt_px * world_per_px, STATE.extent / 1200.0)
                STATE.displayed_pids = kept_pids.copy()
                if use_workbench:
                    mesh = _create_billboard_quad_mesh(
                        "PixelScenario_PointsMesh", pts, cols_lin, radius, STATE.last_cam_dir, point_ids=kept_pids
                    )
                    STATE.displayed_billboard_centers_f64 = _mesh_grouped_centers_f64(mesh, 4)
                    obj = _mark_owned(bpy.data.objects.new("PixelScenario_Points", mesh), role="geometry", scene_uid=scene_uid)
                    obj[GEO_KIND_PROP] = "billboards"
                    geo_col.objects.link(obj)
                else:
                    pts_f32 = np.ascontiguousarray(pts, dtype=np.float32)
                    mesh = _create_or_update_point_mesh(
                        "PixelScenario_PointsMesh", pts_f32, cols_lin, id_attr=(PID_ATTR, kept_pids)
                    )
                    STATE.displayed_point_coords_f32 = pts_f32.copy()
                    obj = _mark_owned(bpy.data.objects.new("PixelScenario_Points", mesh), role="geometry", scene_uid=scene_uid)
                    obj[GEO_KIND_PROP] = "points"
                    geo_col.objects.link(obj)
                    mat = _make_unlit_point_material("PixelScenario_PointMat")
                    mod = obj.modifiers.new("PointsGN", "NODES")
                    mod.node_group = _build_gn_points("PixelScenario_PointsGN", radius, mat)
                primary_obj = obj

            elif mode == "voxel":
                vsize = float(voxel_size) if (voxel_size and voxel_size > 0.0) else (STATE.extent / 64.0 or 1.0)
                v_centers, v_rgb, v_order, v_bounds = voxelize_point_cloud_with_groups(pts, cols_srgb, vsize)
                v_lin = srgb_u8_to_linear_rgba(v_rgb)
                v_ids = np.arange(len(v_centers), dtype=np.int32)
                STATE.displayed_voxel_point_pids = kept_pids[v_order] if len(v_order) > 0 else np.empty((0,), dtype=np.int32)
                STATE.displayed_voxel_bounds = v_bounds
                STATE.displayed_voxel_count = len(v_centers)
                if use_workbench:
                    mesh = _create_voxel_cube_mesh(
                        "PixelScenario_VoxelsMesh", v_centers, v_lin, vsize, voxel_ids=v_ids
                    )
                    STATE.displayed_voxel_centers_f64 = _mesh_grouped_centers_f64(mesh, 8)
                    obj = _mark_owned(bpy.data.objects.new("PixelScenario_Voxels", mesh), role="geometry", scene_uid=scene_uid)
                    obj[GEO_KIND_PROP] = "voxel_cubes"
                    geo_col.objects.link(obj)
                else:
                    v_centers_f32 = np.ascontiguousarray(v_centers, dtype=np.float32)
                    mesh = _create_or_update_point_mesh(
                        "PixelScenario_VoxelsMesh", v_centers_f32, v_lin, id_attr=(VID_ATTR, v_ids)
                    )
                    STATE.displayed_voxel_centers_f32 = v_centers_f32.copy()
                    obj = _mark_owned(bpy.data.objects.new("PixelScenario_Voxels", mesh), role="geometry", scene_uid=scene_uid)
                    obj[GEO_KIND_PROP] = "voxels"
                    geo_col.objects.link(obj)
                    mat = _make_shaded_material(
                        "PixelScenario_VoxelMat",
                        attribute_type="INSTANCER",
                        roughness=0.80,
                        ao_distance=0.05 * STATE.extent,
                        ao_strength=0.25,
                    )
                    mod = obj.modifiers.new("VoxelsGN", "NODES")
                    mod.node_group = _build_gn_voxels("PixelScenario_VoxelsGN", vsize, mat)
                primary_obj = obj

            elif mode == "mesh":
                if STATE.mesh_method == "blender_volume":
                    vol_voxel = (
                        float(STATE.mesh_voxel_size)
                        if STATE.mesh_voxel_size > 0.0
                        else max(STATE.extent / 110.0, 1e-4)
                    )
                    vol_radius = vol_voxel * 1.85
                    pts_f32 = np.ascontiguousarray(pts, dtype=np.float32)
                    STATE.displayed_pids = kept_pids.copy()
                    STATE.displayed_point_coords_f32 = pts_f32.copy()
                    mesh = _create_or_update_point_mesh(
                        "PixelScenario_VolSourceMesh", pts_f32, cols_lin, id_attr=(PID_ATTR, kept_pids)
                    )
                    obj = _mark_owned(bpy.data.objects.new("PixelScenario_VolumeMesh", mesh), role="geometry", scene_uid=scene_uid)
                    obj[GEO_KIND_PROP] = "volume_mesh"
                    geo_col.objects.link(obj)
                    mat = _make_shaded_material(
                        "PixelScenario_MeshMat",
                        attribute_type="GEOMETRY",
                        roughness=0.76,
                        ao_distance=0.06 * STATE.extent,
                        ao_strength=0.30,
                    )
                    mod = obj.modifiers.new("VolumeMeshGN", "NODES")
                    mod.node_group = _build_gn_volume_mesh("PixelScenario_VolumeMeshGN", vol_voxel, vol_radius, mat)
                    primary_obj = obj
                else:
                    cfg = pv_renderer.ReconstructionConfig(
                        method=STATE.mesh_method,
                        open3d_python=STATE.open3d_python,
                        open3d_voxel_size=STATE.mesh_voxel_size,
                        camera_direction=tuple(float(v) for v in direction),
                    )
                    if len(pts) > 0:
                        rec = pv_renderer.reconstruct_surface_mesh(pts, cols_srgb.astype(np.float64) / 255.0, cfg)
                        mesh = _create_triangle_mesh("PixelScenario_Open3DMesh", rec.vertices, rec.triangles, rec.colors)
                    else:
                        mesh = _create_or_update_point_mesh("PixelScenario_Open3DMesh", pts, cols_lin)
                    obj = _mark_owned(bpy.data.objects.new("PixelScenario_Open3DMesh", mesh), role="geometry", scene_uid=scene_uid)
                    obj[GEO_KIND_PROP] = "open3d_mesh"
                    geo_col.objects.link(obj)
                    mat = _make_shaded_material(
                        "PixelScenario_MeshMat",
                        attribute_type="GEOMETRY",
                        roughness=0.76,
                        ao_distance=0.06 * STATE.extent,
                        ao_strength=0.30,
                    )
                    obj.data.materials.append(mat)
                    primary_obj = obj

            elif mode == "hybrid":
                # Layer 1: Solid structural base (voxel or volume mesh) with AO + shadows.
                # Slightly recessed along the view ray (-direction) so the solid backing reduces
                # background pinholes and casts AO/shadows without poking through flat point surfaces.
                ao_dist = 0.075 * STATE.extent
                view_unit = STATE.last_cam_dir

                if hybrid_base == "mesh":
                    vol_voxel = (
                        float(STATE.mesh_voxel_size)
                        if STATE.mesh_voxel_size > 0.0
                        else max(STATE.extent / 105.0, 1e-4)
                    )
                    recess = -view_unit * (0.45 * vol_voxel)
                    recessed_pts_f32 = (
                        np.ascontiguousarray(pts + recess, dtype=np.float32)
                        if len(pts) > 0
                        else np.empty((0, 3), dtype=np.float32)
                    )
                    STATE.displayed_hybrid_base_pids = kept_pids.copy()
                    STATE.displayed_hybrid_base_coords_f32 = recessed_pts_f32.copy()
                    base_mesh = _create_or_update_point_mesh(
                        "PixelScenario_HybridBaseMesh",
                        recessed_pts_f32,
                        cols_lin,
                        id_attr=(PID_ATTR, kept_pids),
                    )
                    base_obj = _mark_owned(bpy.data.objects.new("PixelScenario_HybridBase", base_mesh), role="geometry", scene_uid=scene_uid)
                    base_obj[GEO_KIND_PROP] = "hybrid_base_mesh"
                    geo_col.objects.link(base_obj)
                    base_mat = _make_shaded_material(
                        "PixelScenario_HybridBaseMat",
                        attribute_type="GEOMETRY",
                        roughness=0.84,
                        ao_distance=ao_dist,
                        ao_strength=0.45,
                    )
                    mod = base_obj.modifiers.new("HybridBaseGN", "NODES")
                    mod.node_group = _build_gn_volume_mesh(
                        "PixelScenario_HybridBaseGN", vol_voxel, vol_voxel * 1.75, base_mat
                    )
                else:
                    vsize = float(voxel_size) if (voxel_size and voxel_size > 0.0) else (STATE.extent / 96.0 or 1.0)
                    v_centers, v_rgb, v_order, v_bounds = voxelize_point_cloud_with_groups(pts, cols_srgb, vsize)
                    v_lin = srgb_u8_to_linear_rgba(v_rgb)
                    v_ids = np.arange(len(v_centers), dtype=np.int32)
                    STATE.displayed_voxel_point_pids = kept_pids[v_order] if len(v_order) > 0 else np.empty((0,), dtype=np.int32)
                    STATE.displayed_voxel_bounds = v_bounds
                    STATE.displayed_voxel_count = len(v_centers)
                    recess = -view_unit * (0.45 * vsize)
                    recessed_centers_f32 = (
                        np.ascontiguousarray(v_centers + recess, dtype=np.float32)
                        if len(v_centers) > 0
                        else np.empty((0, 3), dtype=np.float32)
                    )
                    if use_workbench:
                        base_mesh = _create_voxel_cube_mesh(
                            "PixelScenario_HybridBaseMesh", recessed_centers_f32, v_lin, vsize * 0.96, voxel_ids=v_ids
                        )
                        STATE.displayed_voxel_centers_f64 = _mesh_grouped_centers_f64(base_mesh, 8)
                        base_obj = _mark_owned(bpy.data.objects.new("PixelScenario_HybridBase", base_mesh), role="geometry", scene_uid=scene_uid)
                        base_obj[GEO_KIND_PROP] = "voxel_cubes"
                        geo_col.objects.link(base_obj)
                    else:
                        base_mesh = _create_or_update_point_mesh(
                            "PixelScenario_HybridBaseMesh", recessed_centers_f32, v_lin, id_attr=(VID_ATTR, v_ids)
                        )
                        STATE.displayed_voxel_centers_f32 = recessed_centers_f32.copy()
                        base_obj = _mark_owned(bpy.data.objects.new("PixelScenario_HybridBase", base_mesh), role="geometry", scene_uid=scene_uid)
                        base_obj[GEO_KIND_PROP] = "voxels"
                        geo_col.objects.link(base_obj)
                        base_mat = _make_shaded_material(
                            "PixelScenario_HybridBaseMat",
                            attribute_type="INSTANCER",
                            roughness=0.85,
                            ao_distance=ao_dist,
                            ao_strength=0.45,
                        )
                        mod = base_obj.modifiers.new("HybridBaseGN", "NODES")
                        mod.node_group = _build_gn_voxels("PixelScenario_HybridBaseGN", vsize * 0.96, base_mat)
                primary_obj = base_obj

                # Layer 2: High-detail original point-cloud color splats with AO + balanced shading.
                if hybrid_point_blend > 0.0:
                    detail_scale = 0.65 + 0.50 * hybrid_point_blend
                    pt_radius = max(0.50 * point_size * detail_scale * world_per_px, STATE.extent / 900.0)
                    STATE.displayed_pids = kept_pids.copy()
                    if use_workbench:
                        pt_mesh = _create_billboard_quad_mesh(
                            "PixelScenario_HybridPointsMesh", pts, cols_lin, pt_radius, view_unit, point_ids=kept_pids
                        )
                        STATE.displayed_billboard_centers_f64 = _mesh_grouped_centers_f64(pt_mesh, 4)
                        pt_obj = _mark_owned(bpy.data.objects.new("PixelScenario_HybridPoints", pt_mesh), role="geometry", scene_uid=scene_uid)
                        pt_obj[GEO_KIND_PROP] = "billboards"
                        geo_col.objects.link(pt_obj)
                    else:
                        pts_f32 = np.ascontiguousarray(pts, dtype=np.float32)
                        pt_mesh = _create_or_update_point_mesh(
                            "PixelScenario_HybridPointsMesh", pts_f32, cols_lin, id_attr=(PID_ATTR, kept_pids)
                        )
                        STATE.displayed_point_coords_f32 = pts_f32.copy()
                        pt_obj = _mark_owned(bpy.data.objects.new("PixelScenario_HybridPoints", pt_mesh), role="geometry", scene_uid=scene_uid)
                        pt_obj[GEO_KIND_PROP] = "points"
                        geo_col.objects.link(pt_obj)
                        pt_mat = _make_hybrid_point_material(hybrid_point_blend, ao_dist)
                        pt_mod = pt_obj.modifiers.new("HybridPointsGN", "NODES")
                        pt_mod.node_group = _build_gn_points("PixelScenario_HybridPointsGN", pt_radius, pt_mat)
                    primary_obj = pt_obj

            eff_offset = np.asarray(
                target_offset if target_offset is not None else STATE.target_offset,
                dtype=np.float64,
            )
            eff_rot = np.asarray(
                target_rotation if target_rotation is not None else STATE.target_rotation,
                dtype=np.float64,
            )
            eff_scale = np.asarray(
                target_scale if target_scale is not None else STATE.target_scale,
                dtype=np.float64,
            )
            STATE.target_offset = eff_offset.copy()
            STATE.target_rotation = eff_rot.copy()
            STATE.target_scale = eff_scale.copy()
            _apply_target_transform_to_geometry(scene, eff_offset, eff_rot, eff_scale)

            if primary_obj is not None and view_layer is not None:
                if was_selected_geo:
                    try:
                        primary_obj.select_set(True)
                    except Exception:
                        pass
                if was_active_geo:
                    try:
                        view_layer.objects.active = primary_obj
                    except Exception:
                        pass

        finally:
            STATE.is_updating = False

    def _read_blender_png_rgba(png_path: Path) -> np.ndarray:
        """Read a rendered PNG back into (H, W, 4) uint8 RGBA (top-down) via Blender without PIL."""
        img = bpy.data.images.load(str(png_path), check_existing=False)
        try:
            img.colorspace_settings.name = "Non-Color"
            w, h = int(img.size[0]), int(img.size[1])
            buf = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            arr = buf.reshape((h, w, 4))[::-1]
            return np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        finally:
            bpy.data.images.remove(img)

    def _render_to_png(
        scene,
        output_path: Path,
        mode: str,
        resolution: int,
        pixel_size: int,
        palette_size: int,
        direct_grid: bool,
        apply_palette: bool = False,
    ) -> None:
        """Render current scene to PNG, applying pixel-art and/or palette quantization when needed."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        needs_pixelize = (mode == "pixel") or (pixel_size > 1)
        needs_palette_only = (not needs_pixelize) and apply_palette
        if not needs_pixelize and not needs_palette_only:
            scene.render.filepath = str(output_path)
            bpy.ops.render.render(write_still=True)
            return

        with tempfile.NamedTemporaryFile(prefix="ps_blender_", suffix=".png", delete=False) as tf:
            tmp_png = Path(tf.name)
        try:
            scene.render.filepath = str(tmp_png)
            bpy.ops.render.render(write_still=True)
            rgba = _read_blender_png_rgba(tmp_png)
            if needs_pixelize:
                processed = pixelize_rgba(
                    rgba,
                    resolution=resolution,
                    pixel_size=pixel_size,
                    palette_size=palette_size,
                    already_grid=direct_grid,
                )
            else:
                processed = rgba.copy()
                fg = processed[..., 3] > 0
                if fg.any():
                    processed[fg, :3] = quantize_median_cut(processed[fg, :3], palette_size)
                processed[~fg, :3] = 0
            write_png_rgba(output_path, processed)
        finally:
            if tmp_png.exists():
                tmp_png.unlink()

    def _populate_scene_state(
        scene,
        ply_path: Path,
        points: np.ndarray,
        colors_srgb: np.ndarray,
        args: argparse.Namespace,
    ) -> None:
        reg = _get_runtime_registry()
        session_id = str(reg.get("active_session_id", ""))
        if not session_id:
            session_id = uuid.uuid4().hex
            reg["active_session_id"] = session_id
        model_gen = int(reg.get("model_generation", 0)) + 1
        reg["model_generation"] = model_gen
        scene_uid = str(scene[SCENE_UID_PROP])
        scene_ptr = int(scene.as_pointer())
        reg["active_scene_uid"] = scene_uid
        reg["active_scene_ptr"] = scene_ptr
        scene[SESSION_PROP] = session_id
        scene[MODEL_GEN_PROP] = model_gen

        STATE.reset()
        STATE.loaded = True
        STATE.session_id = session_id
        STATE.owned_scene_uid = scene_uid
        STATE.owned_scene_ptr = scene_ptr
        STATE.model_generation = model_gen
        STATE.ply_path = ply_path
        STATE.orig_points = points.copy()
        STATE.orig_colors_srgb = colors_srgb.copy()
        STATE.orig_colors_lin_rgba = srgb_u8_to_linear_rgba(colors_srgb)
        STATE.points = points.copy()
        STATE.colors_srgb = colors_srgb.copy()
        STATE.colors_lin_rgba = STATE.orig_colors_lin_rgba.copy()
        STATE.deleted_mask = np.zeros(len(points), dtype=bool)
        pmin = points.min(axis=0)
        pmax = points.max(axis=0)
        STATE.center = 0.5 * (pmin + pmax)
        spans = pmax - pmin
        STATE.extent = float(spans.max()) or 1.0
        STATE.diag_length = float(np.linalg.norm(spans)) or 1.0
        STATE.half_frame = _compute_half_frame(points, STATE.center, args.azimuth, args.elevation, args.angles)
        STATE.mesh_method = args.mesh_method
        STATE.mesh_voxel_size = float(args.mesh_voxel_size)
        STATE.open3d_python = args.open3d_python
        STATE.camera_projection = args.camera_projection
        STATE.fov = float(args.fov)
        STATE.engine = args.engine
        STATE.samples = int(args.samples)
        STATE.palette_size_explicit = bool(getattr(args, "palette_size_explicit", False))
        STATE.target_offset = np.asarray(getattr(args, "target_offset", (0.0, 0.0, 0.0)), dtype=np.float64).copy()
        STATE.target_rotation = np.zeros(3, dtype=np.float64)
        STATE.target_scale = np.asarray(getattr(args, "target_scale", (1.0, 1.0, 1.0)), dtype=np.float64).copy()
        STATE.initial_azimuth = float(args.azimuth)
        STATE.initial_elevation = float(args.elevation)
        STATE.initial_margin = float(args.margin)
        STATE.angles = tuple(float(a) for a in getattr(args, "angles", (0.0, 90.0, 180.0, 270.0)))
        if getattr(args, "output_dir", None) is not None:
            STATE.output_dir = Path(args.output_dir)

    def _initialize_empty_gui_scene(scene, args: argparse.Namespace) -> None:
        """Prepare an empty owned PixelScenario scene in GUI mode so the user can pick a PLY in the panel."""
        reg = _get_runtime_registry()
        session_id = str(reg.get("active_session_id", ""))
        if not session_id:
            session_id = uuid.uuid4().hex
            reg["active_session_id"] = session_id
        model_gen = int(reg.get("model_generation", 0)) + 1
        reg["model_generation"] = model_gen
        scene_uid = str(scene[SCENE_UID_PROP])
        scene_ptr = int(scene.as_pointer())
        reg["active_scene_uid"] = scene_uid
        reg["active_scene_ptr"] = scene_ptr
        scene[SESSION_PROP] = session_id
        scene[MODEL_GEN_PROP] = model_gen

        STATE.reset()
        STATE.loaded = False
        STATE.session_id = session_id
        STATE.owned_scene_uid = scene_uid
        STATE.owned_scene_ptr = scene_ptr
        STATE.model_generation = model_gen
        STATE.mesh_method = args.mesh_method
        STATE.mesh_voxel_size = float(args.mesh_voxel_size)
        STATE.open3d_python = args.open3d_python
        STATE.camera_projection = args.camera_projection
        STATE.fov = float(args.fov)
        STATE.engine = args.engine
        STATE.samples = int(args.samples)
        STATE.palette_size_explicit = bool(getattr(args, "palette_size_explicit", False))
        STATE.target_offset = np.asarray(getattr(args, "target_offset", (0.0, 0.0, 0.0)), dtype=np.float64).copy()
        STATE.target_rotation = np.zeros(3, dtype=np.float64)
        STATE.target_scale = np.asarray(getattr(args, "target_scale", (1.0, 1.0, 1.0)), dtype=np.float64).copy()
        STATE.initial_azimuth = float(args.azimuth)
        STATE.initial_elevation = float(args.elevation)
        STATE.initial_margin = float(args.margin)
        STATE.angles = tuple(float(a) for a in getattr(args, "angles", (0.0, 90.0, 180.0, 270.0)))
        STATE.output_dir = args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT_DIR

        _populate_props_from_args(scene, args, STATE.output_dir, displayed_azimuth=args.azimuth)
        _configure_render_settings(
            scene=scene,
            mode=args.mode,
            resolution=args.resolution,
            pixel_size=args.pixel_size,
            engine_pref=args.engine,
            samples_override=args.samples,
            background=bpy.app.background,
        )
        _configure_gui_viewport(force_camera_view=False)

    def _is_active_owned_scene(scene, require_loaded: bool = True) -> bool:
        if (require_loaded and not STATE.loaded) or not _is_owned_scene(scene):
            return False
        reg = _get_runtime_registry()
        scene_uid = str(scene.get(SCENE_UID_PROP, ""))
        scene_ptr = int(scene.as_pointer())
        return (
            scene_ptr == STATE.owned_scene_ptr
            and scene_ptr == int(reg.get("active_scene_ptr", 0) or 0)
            and scene_uid == STATE.owned_scene_uid
            and scene_uid == str(reg.get("active_scene_uid", ""))
            and str(scene.get(SESSION_PROP, "")) == STATE.session_id
            and str(reg.get("active_session_id", "")) == STATE.session_id
            and int(scene.get(MODEL_GEN_PROP, -1)) == STATE.model_generation
            and int(reg.get("model_generation", -1)) == STATE.model_generation
        )

    def _load_ply_into_active_scene(
        scene,
        ply_path: Path,
        reset_offset: bool = True,
    ) -> tuple[bool, str]:
        """Validate and load a PLY directly into the active owned scene while preserving panel settings."""
        if not _is_active_owned_scene(scene, require_loaded=False):
            return False, "Active scene is not a Pixel Scenario renderer scene."
        resolved = ply_path.expanduser()
        if resolved.suffix.lower() != ".ply" or not resolved.is_file():
            return False, f"Arquivo PLY inválido ou inexistente: {resolved}"

        try:
            points, colors_srgb = load_ply_point_cloud(resolved)
        except (OSError, RuntimeError, ValueError) as err:
            return False, f"Falha ao ler PLY '{resolved.name}': {err}"

        _cancel_active_timer()
        props = scene.pixel_scenario
        reg = _get_runtime_registry()
        session_id = str(reg.get("active_session_id", "")) or uuid.uuid4().hex
        reg["active_session_id"] = session_id
        model_gen = int(reg.get("model_generation", 0)) + 1
        reg["model_generation"] = model_gen
        scene_uid = str(scene[SCENE_UID_PROP])
        scene_ptr = int(scene.as_pointer())
        reg["active_scene_uid"] = scene_uid
        reg["active_scene_ptr"] = scene_ptr
        scene[SESSION_PROP] = session_id
        scene[MODEL_GEN_PROP] = model_gen

        saved_mesh_method = STATE.mesh_method
        saved_mesh_voxel = STATE.mesh_voxel_size
        saved_open3d_py = STATE.open3d_python
        saved_proj = STATE.camera_projection
        saved_fov = STATE.fov
        saved_engine = STATE.engine
        saved_samples = STATE.samples
        saved_palette_explicit = STATE.palette_size_explicit
        saved_angles = STATE.angles
        saved_out_dir = STATE.output_dir
        saved_init_az = STATE.initial_azimuth
        saved_init_el = STATE.initial_elevation
        saved_init_margin = STATE.initial_margin
        new_offset = np.zeros(3, dtype=np.float64) if reset_offset else _get_target_offset(props)
        new_rot = np.zeros(3, dtype=np.float64) if reset_offset else _get_target_rotation(props)
        new_scale = np.ones(3, dtype=np.float64) if reset_offset else _get_target_scale(props)

        STATE.reset()
        STATE.loaded = True
        STATE.session_id = session_id
        STATE.owned_scene_uid = scene_uid
        STATE.owned_scene_ptr = scene_ptr
        STATE.model_generation = model_gen
        STATE.ply_path = resolved
        STATE.orig_points = points.copy()
        STATE.orig_colors_srgb = colors_srgb.copy()
        STATE.orig_colors_lin_rgba = srgb_u8_to_linear_rgba(colors_srgb)
        STATE.points = points.copy()
        STATE.colors_srgb = colors_srgb.copy()
        STATE.colors_lin_rgba = STATE.orig_colors_lin_rgba.copy()
        STATE.deleted_mask = np.zeros(len(points), dtype=bool)
        pmin = points.min(axis=0)
        pmax = points.max(axis=0)
        STATE.center = 0.5 * (pmin + pmax)
        spans = pmax - pmin
        STATE.extent = float(spans.max()) or 1.0
        STATE.diag_length = float(np.linalg.norm(spans)) or 1.0
        STATE.half_frame = _compute_half_frame(points, STATE.center, props.azimuth, props.elevation, saved_angles)
        STATE.mesh_method = saved_mesh_method
        STATE.mesh_voxel_size = saved_mesh_voxel
        STATE.open3d_python = saved_open3d_py
        STATE.camera_projection = saved_proj
        STATE.fov = saved_fov
        STATE.engine = saved_engine
        STATE.samples = saved_samples
        STATE.palette_size_explicit = saved_palette_explicit
        STATE.angles = saved_angles
        STATE.output_dir = saved_out_dir
        STATE.initial_azimuth = saved_init_az
        STATE.initial_elevation = saved_init_el
        STATE.initial_margin = saved_init_margin
        STATE.target_offset = new_offset.copy()
        STATE.target_rotation = new_rot.copy()
        STATE.target_scale = new_scale.copy()

        STATE.is_updating = True
        try:
            props.input_ply = str(resolved)
            props.export_ply_path = _default_export_ply_path(resolved)
            props.output_path = str(saved_out_dir / f"{resolved.stem}_current.png")
            if reset_offset:
                props.target_offset = (0.0, 0.0, 0.0)
                props.target_rotation = (0.0, 0.0, 0.0)
                props.target_scale = (1.0, 1.0, 1.0)
        finally:
            STATE.is_updating = False

        _configure_render_settings(
            scene=scene,
            mode=props.mode,
            resolution=props.resolution,
            pixel_size=props.pixel_size,
            engine_pref=STATE.engine,
            samples_override=STATE.samples,
            background=bpy.app.background,
        )
        _, direction, ortho_scale = _update_camera_transform(
            scene=scene,
            azimuth_deg=props.azimuth,
            elevation_deg=props.elevation,
            margin=props.margin,
            mode=props.mode,
            point_size=props.point_size,
            resolution=props.resolution,
            pixel_size=props.pixel_size,
            target_offset=new_offset,
            target_rotation=new_rot,
            target_scale=new_scale,
        )
        _rebuild_scene_geometry(
            scene=scene,
            mode=props.mode,
            direction=direction,
            ortho_scale=ortho_scale,
            resolution=props.resolution,
            pixel_size=props.pixel_size,
            point_size=props.point_size,
            voxel_size=props.voxel_size if props.voxel_size > 0.0 else None,
            hybrid_base=props.hybrid_base,
            hybrid_point_blend=props.hybrid_point_blend,
            auto_remove_walls=props.auto_remove_walls,
            wall_margin=props.cutaway_wall_margin,
            ceiling_cut=props.cutaway_ceiling_cut,
            remove_floating=not props.cutaway_keep_floating,
            target_offset=new_offset,
            target_rotation=new_rot,
            target_scale=new_scale,
            sync_edits=False,
        )
        _configure_gui_viewport(force_camera_view=True)
        return True, f"Carregado: {resolved.name} ({len(points):,} pontos)."

    # -------------------------------------------------------------------------
    # Interactive 3D Viewport N-Panel & Live Camera Watcher (GUI Mode)
    # -------------------------------------------------------------------------

    def _camera_direction_and_scale(scene, props) -> tuple[np.ndarray, float]:
        offset = _get_target_offset(props)
        rot = _get_target_rotation(props)
        scl = _get_target_scale(props)
        fallback = np.asarray(pv_renderer.camera_direction_from_angles(props.azimuth, props.elevation), dtype=np.float64)
        cam = scene.camera
        if cam is not None:
            cam_pos = np.array(
                [cam.matrix_world.translation.x, cam.matrix_world.translation.y, cam.matrix_world.translation.z],
                dtype=np.float64,
            )
            direction = _camera_local_direction(cam_pos, offset, rot, scl, fallback)
            ortho_scale = (
                float(cam.data.ortho_scale)
                if cam.data.type == "ORTHO"
                else 2.0 * STATE.half_frame * props.margin
            )
            return direction, ortho_scale
        return fallback, 2.0 * STATE.half_frame * props.margin

    def _export_edited_ply(scene, destination: Path | None = None) -> tuple[bool, str]:
        """Sync pending Blender edits and export the edited point cloud as a binary PLY file."""
        if not _is_active_owned_scene(scene):
            return False, "Active scene is not a Pixel Scenario renderer scene."
        _sync_user_edits_from_scene(scene, exit_edit_mode=True)
        props = scene.pixel_scenario

        if destination is not None:
            out_path = destination.expanduser()
        else:
            raw_path = (props.export_ply_path or "").strip()
            if raw_path:
                out_path = Path(bpy.path.abspath(raw_path)).expanduser()
            else:
                out_path = Path(_default_export_ply_path(STATE.ply_path))

        if out_path.is_dir():
            stem = STATE.ply_path.stem if STATE.ply_path is not None else "point_cloud"
            out_path = out_path / f"{stem}_edited.ply"
        elif out_path.suffix.lower() != ".ply":
            out_path = out_path.with_name(out_path.name + ".ply")

        if STATE.ply_path is not None:
            try:
                same_source = out_path.resolve(strict=False) == STATE.ply_path.resolve(strict=False)
            except OSError:
                same_source = os.path.abspath(str(out_path)) == os.path.abspath(str(STATE.ply_path))
            if same_source:
                return (
                    False,
                    f"Refusing to overwrite the currently loaded source PLY '{STATE.ply_path.name}'. "
                    "Choose a different output path.",
                )

        n_total = len(STATE.points)
        if len(STATE.deleted_mask) != n_total:
            STATE.deleted_mask = np.zeros(n_total, dtype=bool)
        alive_pids = np.flatnonzero(~STATE.deleted_mask)
        if len(alive_pids) == 0:
            return False, "No points remaining to export (all points were deleted)."

        pts = STATE.points[alive_pids].copy()
        cols_srgb = STATE.colors_srgb[alive_pids].copy()

        cutaway_applied = False
        if props.export_apply_cutaway:
            if not props.auto_remove_walls:
                return (
                    False,
                    "Cannot export with active wall cutaway because Auto Remove Walls is disabled.",
                )
            cutaway = _ensure_cutaway_model(
                props.cutaway_wall_margin,
                props.cutaway_ceiling_cut,
                not props.cutaway_keep_floating,
            )
            if cutaway is None:
                reason = STATE.cutaway_warning or "no structural walls detected"
                return False, f"Cannot export with active wall cutaway: cutaway detection failed ({reason})."
            direction, _ = _camera_direction_and_scale(scene, props)
            try:
                mask = compute_cutaway_mask(pts, direction, cutaway)
            except ValueError as err:
                return False, f"Cannot export with active wall cutaway: {err}."
            pts = pts[mask]
            cols_srgb = cols_srgb[mask]
            if len(pts) == 0:
                return False, "Cannot export with active wall cutaway: no points remaining after cutaway."
            cutaway_applied = True

        offset = STATE.target_offset.copy()
        rot = STATE.target_rotation.copy()
        scl = STATE.target_scale.copy()
        if props.export_apply_transform and not _is_identity_transform(offset, rot, scl):
            mat = np.asarray(_target_world_matrix(offset, rot, scl), dtype=np.float64)
            pts = pts @ mat[:3, :3].T + mat[:3, 3]

        try:
            write_ply_point_cloud(out_path, pts, cols_srgb)
        except (OSError, ValueError) as err:
            return False, f"Failed to export PLY '{out_path}': {err}"

        props.export_ply_path = str(out_path)
        suffix = " (with active wall cutaway)" if cutaway_applied else ""
        return True, f"Exported {len(pts):,} points{suffix} to {out_path}"

    def _sync_from_props(scene, force_geometry: bool = False) -> None:
        if not _is_active_owned_scene(scene) or STATE.is_updating:
            return
        props = getattr(scene, "pixel_scenario", None)
        if props is None:
            return
        # Keep geometry synchronized whenever cutaway, hybrid recess, point radii, or Workbench
        # view-facing billboards depend on camera framing/direction/resolution.
        needs_geo = (
            force_geometry
            or props.auto_remove_walls
            or props.mode in ("hybrid", "default", "pixel")
            or _resolve_engine(STATE.engine, bpy.app.background) == "BLENDER_WORKBENCH"
        )
        # Always preserve any manual Blender Edit Mode deletions or G/R/S transforms first!
        _sync_user_edits_from_scene(scene, exit_edit_mode=needs_geo)
        offset = _get_target_offset(props)
        rot = _get_target_rotation(props)
        scl = _get_target_scale(props)
        STATE.target_offset = offset.copy()
        STATE.target_rotation = rot.copy()
        STATE.target_scale = scl.copy()

        _configure_render_settings(
            scene=scene,
            mode=props.mode,
            resolution=props.resolution,
            pixel_size=props.pixel_size,
            engine_pref=STATE.engine,
            samples_override=STATE.samples,
            background=bpy.app.background,
        )
        _, direction, ortho_scale = _update_camera_transform(
            scene=scene,
            azimuth_deg=props.azimuth,
            elevation_deg=props.elevation,
            margin=props.margin,
            mode=props.mode,
            point_size=props.point_size,
            resolution=props.resolution,
            pixel_size=props.pixel_size,
            target_offset=offset,
            target_rotation=rot,
            target_scale=scl,
        )
        if needs_geo:
            _rebuild_scene_geometry(
                scene=scene,
                mode=props.mode,
                direction=direction,
                ortho_scale=ortho_scale,
                resolution=props.resolution,
                pixel_size=props.pixel_size,
                point_size=props.point_size,
                voxel_size=props.voxel_size if props.voxel_size > 0.0 else None,
                hybrid_base=props.hybrid_base,
                hybrid_point_blend=props.hybrid_point_blend,
                auto_remove_walls=props.auto_remove_walls,
                wall_margin=props.cutaway_wall_margin,
                ceiling_cut=props.cutaway_ceiling_cut,
                remove_floating=not props.cutaway_keep_floating,
                target_offset=offset,
                target_rotation=rot,
                target_scale=scl,
                sync_edits=False,
            )
        else:
            _apply_target_transform_to_geometry(scene, offset, rot, scl)
            dn = float(np.linalg.norm(direction))
            STATE.last_cam_dir = (direction / dn) if dn > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _on_geometry_prop_update(self, context) -> None:
        if context is not None and _is_active_owned_scene(getattr(context, "scene", None)):
            _sync_from_props(context.scene, force_geometry=True)

    def _on_camera_prop_update(self, context) -> None:
        if context is not None and _is_active_owned_scene(getattr(context, "scene", None)):
            _sync_from_props(context.scene, force_geometry=False)

    def _on_target_transform_update(self, context) -> None:
        if STATE.is_updating or context is None:
            return
        scene = getattr(context, "scene", None)
        if not _is_active_owned_scene(scene):
            return
        props = getattr(scene, "pixel_scenario", None)
        if props is None:
            return
        offset = _get_target_offset(props)
        rot = _get_target_rotation(props)
        scl = _get_target_scale(props)
        STATE.target_offset = offset.copy()
        STATE.target_rotation = rot.copy()
        STATE.target_scale = scl.copy()
        _apply_target_transform_to_geometry(scene, offset, rot, scl)
        # Re-evaluate view-dependent wall cutaway / hybrid recess / Workbench billboards if angle shifted.
        needs_live = (
            props.auto_remove_walls
            or props.mode == "hybrid"
            or (scene.render.engine == "BLENDER_WORKBENCH" and props.mode in ("default", "pixel"))
        )
        if needs_live:
            cam_dir, _ = _camera_direction_and_scale(scene, props)
            if STATE.last_cam_dir is None or _direction_angle_deg(STATE.last_cam_dir, cam_dir) >= 3.0:
                if not bpy.app.background:
                    now = time.monotonic()
                    elapsed = now - STATE.last_update_time
                    delay = max(0.02, 0.18 - elapsed + 0.01) if elapsed < 0.18 else 0.01
                    _schedule_camera_watch_timer(delay)
                else:
                    _apply_camera_watch_update(scene)

    def _on_palette_prop_update(self, context) -> None:
        if (
            not STATE.is_updating
            and context is not None
            and _is_active_owned_scene(getattr(context, "scene", None))
        ):
            STATE.palette_size_explicit = True

    def _direction_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-9 or nb <= 1e-9:
            return 0.0
        cos_ang = float(np.clip((a / na) @ (b / nb), -1.0, 1.0))
        return math.degrees(math.acos(cos_ang))

    def _has_active_modal_operator() -> bool:
        """Return True if any Blender window currently has a running modal operator (e.g. G/R/S transform)."""
        wm = getattr(bpy.context, "window_manager", None)
        if wm is None:
            return False
        try:
            for win in wm.windows:
                modal_ops = getattr(win, "modal_operators", None)
                if modal_ops and len(modal_ops) > 0:
                    return True
        except Exception:
            return False
        return False

    def _schedule_camera_watch_timer(delay: float) -> None:
        """Schedule (or coalesce) a deferred watch update safely outside depsgraph_update_post."""
        token = (STATE.session_id, STATE.owned_scene_uid, STATE.model_generation)
        STATE.pending_timer_token = token
        if not STATE.trailing_timer_scheduled or not bpy.app.timers.is_registered(_trailing_camera_timer):
            _cancel_active_timer()
            STATE.pending_timer_token = token
            STATE.trailing_timer_scheduled = True
            bpy.app.timers.register(_trailing_camera_timer, first_interval=max(0.01, float(delay)))
            _get_runtime_registry()["active_timer"] = _trailing_camera_timer

    def _apply_camera_watch_update(scene) -> None:
        if not _is_active_owned_scene(scene) or STATE.is_updating:
            return
        if getattr(bpy.context, "mode", "OBJECT") != "OBJECT":
            return
        if not bpy.app.background and _has_active_modal_operator():
            _schedule_camera_watch_timer(0.08)
            return
        props = getattr(scene, "pixel_scenario", None)
        if props is None:
            return
        _sync_transform_from_blender(scene)
        needs_live = (
            props.auto_remove_walls
            or props.mode == "hybrid"
            or (scene.render.engine == "BLENDER_WORKBENCH" and props.mode in ("default", "pixel"))
        )
        if not needs_live:
            return
        cam = scene.camera
        if cam is None:
            return
        cam_dir, ortho_scale = _camera_direction_and_scale(scene, props)
        if STATE.last_cam_dir is not None and _direction_angle_deg(STATE.last_cam_dir, cam_dir) < 3.0:
            return

        _rebuild_scene_geometry(
            scene=scene,
            mode=props.mode,
            direction=cam_dir,
            ortho_scale=ortho_scale,
            resolution=props.resolution,
            pixel_size=props.pixel_size,
            point_size=props.point_size,
            voxel_size=props.voxel_size if props.voxel_size > 0.0 else None,
            hybrid_base=props.hybrid_base,
            hybrid_point_blend=props.hybrid_point_blend,
            auto_remove_walls=props.auto_remove_walls,
            wall_margin=props.cutaway_wall_margin,
            ceiling_cut=props.cutaway_ceiling_cut,
            remove_floating=not props.cutaway_keep_floating,
            target_offset=_get_target_offset(props),
            target_rotation=_get_target_rotation(props),
            target_scale=_get_target_scale(props),
        )

    def _trailing_camera_timer():
        """Coalesced trailing timer bound strictly to (session_id, scene_uid, model_generation)."""
        reg = _get_runtime_registry()
        token = STATE.pending_timer_token
        if token is None:
            if reg.get("active_timer") is _trailing_camera_timer:
                reg["active_timer"] = None
            STATE.trailing_timer_scheduled = False
            return None
        session_id, scene_uid, model_gen = token
        if (
            session_id != str(reg.get("active_session_id", ""))
            or scene_uid != str(reg.get("active_scene_uid", ""))
            or model_gen != int(reg.get("model_generation", -1))
            or session_id != STATE.session_id
            or scene_uid != STATE.owned_scene_uid
            or model_gen != STATE.model_generation
        ):
            if reg.get("active_timer") is _trailing_camera_timer:
                reg["active_timer"] = None
            STATE.trailing_timer_scheduled = False
            STATE.pending_timer_token = None
            return None

        # Never delete/rebuild objects while an interactive modal operator (G/R/S) holds Object* pointers.
        if _has_active_modal_operator():
            return 0.08

        if reg.get("active_timer") is _trailing_camera_timer:
            reg["active_timer"] = None
        STATE.trailing_timer_scheduled = False
        STATE.pending_timer_token = None

        scene = _find_owned_scene(scene_uid=scene_uid, scene_ptr=STATE.owned_scene_ptr)
        if scene is not None and _is_active_owned_scene(scene):
            _apply_camera_watch_update(scene)
        return None

    _trailing_camera_timer._pixel_scenario_timer = True  # type: ignore[attr-defined]

    def _camera_depsgraph_watcher(scene, depsgraph) -> None:
        """Live camera/transform watcher: read-only inside depsgraph, deferring all mutations to timers."""
        if bpy.app.background or STATE.is_updating or not _is_active_owned_scene(scene):
            return
        # Never interrupt Edit Mode while the user is manually deleting or editing points!
        if getattr(bpy.context, "mode", "OBJECT") != "OBJECT":
            return
        props = getattr(scene, "pixel_scenario", None)
        if props is None:
            return

        # Never mutate objects or rebuild geometry while a modal operator (e.g. G/R/S) is active.
        if _has_active_modal_operator():
            _schedule_camera_watch_timer(0.08)
            return

        # Defer syncing manual G/R/S edits outside depsgraph_update_post.
        if _has_unsynced_blender_transform(scene):
            _schedule_camera_watch_timer(0.02)
            return

        needs_live = (
            props.auto_remove_walls
            or props.mode == "hybrid"
            or (scene.render.engine == "BLENDER_WORKBENCH" and props.mode in ("default", "pixel"))
        )
        if not needs_live:
            return
        cam = scene.camera
        if cam is None:
            return

        cam_dir, _ = _camera_direction_and_scale(scene, props)

        # Full 3D direction comparison avoids spurious rebuilds for unchanged vertical cameras.
        if STATE.last_cam_dir is not None and _direction_angle_deg(STATE.last_cam_dir, cam_dir) < 3.0:
            return

        # Always defer object removal/rebuild to a timer outside depsgraph_update_post.
        now = time.monotonic()
        elapsed = now - STATE.last_update_time
        delay = max(0.02, 0.18 - elapsed + 0.01) if elapsed < 0.18 else 0.01
        _schedule_camera_watch_timer(delay)

    _camera_depsgraph_watcher._pixel_scenario_handler = True  # type: ignore[attr-defined]

    class PixelScenarioProperties(bpy.types.PropertyGroup):
        _pixel_scenario_ui_class = True

    # Populate real _PropertyDeferred annotations directly so register_class works even when the
    # module is executed via spec_from_file_location without being inserted into sys.modules.
    PixelScenarioProperties.__annotations__ = {
        "input_ply": bpy.props.StringProperty(
            name="Target PLY",
            description="Point cloud PLY file loaded in the scene",
            subtype="FILE_PATH",
            default="",
        ),
        "target_offset": bpy.props.FloatVectorProperty(
            name="Target Position",
            description="Move the target point cloud along world X, Y, and Z axes",
            size=3,
            subtype="TRANSLATION",
            default=(0.0, 0.0, 0.0),
            precision=3,
            step=10,
            update=_on_target_transform_update,
        ),
        "target_rotation": bpy.props.FloatVectorProperty(
            name="Target Rotation",
            description="Rotate the target point cloud around X, Y, and Z axes",
            size=3,
            subtype="EULER",
            default=(0.0, 0.0, 0.0),
            precision=2,
            update=_on_target_transform_update,
        ),
        "target_scale": bpy.props.FloatVectorProperty(
            name="Target Scale",
            description="Scale the target point cloud along X, Y, and Z axes",
            size=3,
            subtype="XYZ",
            default=(1.0, 1.0, 1.0),
            precision=3,
            step=10,
            update=_on_target_transform_update,
        ),
        "mode": bpy.props.EnumProperty(
            name="Mode",
            items=[
                ("default", "Default (Points)", "Point cloud with original PLY RGB colors"),
                ("mesh", "Mesh", "Reconstructed colored surface mesh"),
                ("pixel", "Pixel Art", "Crisp pixelated & palette-quantized isometric render"),
                ("voxel", "Voxel", "3D voxelized colored cubes"),
                ("hybrid", "Hybrid", "Solid AO/shadowed base + high-detail point cloud splats"),
            ],
            default="default",
            update=_on_geometry_prop_update,
        ),
        "auto_remove_walls": bpy.props.BoolProperty(
            name="Auto Remove Walls (Camera)",
            description="Dynamically remove ceiling and camera-facing structural walls",
            default=False,
            update=_on_geometry_prop_update,
        ),
        "cutaway_wall_margin": bpy.props.FloatProperty(
            name="Wall Margin",
            default=0.02,
            min=0.0,
            max=0.45,
            step=1,
            update=_on_geometry_prop_update,
        ),
        "cutaway_ceiling_cut": bpy.props.FloatProperty(
            name="Ceiling Cut",
            default=0.12,
            min=0.0,
            max=0.75,
            step=1,
            update=_on_geometry_prop_update,
        ),
        "cutaway_keep_floating": bpy.props.BoolProperty(
            name="Keep Floating Fragments",
            default=False,
            update=_on_geometry_prop_update,
        ),
        "pixel_size": bpy.props.IntProperty(
            name="Pixel Size",
            description="Pixelation block size (1 = off, >1 enables pixelation pass)",
            default=1,
            min=1,
            max=64,
            update=_on_geometry_prop_update,
        ),
        "palette_size": bpy.props.IntProperty(
            name="Palette Size",
            description="Maximum quantized foreground colors (1..256)",
            default=32,
            min=1,
            max=256,
            update=_on_palette_prop_update,
        ),
        "point_size": bpy.props.FloatProperty(
            name="Point Size",
            default=4.0,
            min=0.5,
            max=32.0,
            update=_on_geometry_prop_update,
        ),
        "voxel_size": bpy.props.FloatProperty(
            name="Voxel Size (0=Auto)",
            default=0.0,
            min=0.0,
            max=10.0,
            precision=4,
            update=_on_geometry_prop_update,
        ),
        "hybrid_base": bpy.props.EnumProperty(
            name="Hybrid Base",
            items=[
                ("voxel", "Voxel Base", "Fast solid voxel structural backing"),
                ("mesh", "Volume Mesh Base", "Smooth Points-to-Volume mesh backing"),
            ],
            default="voxel",
            update=_on_geometry_prop_update,
        ),
        "hybrid_point_blend": bpy.props.FloatProperty(
            name="Point Blend",
            default=0.65,
            min=0.0,
            max=1.0,
            subtype="FACTOR",
            update=_on_geometry_prop_update,
        ),
        "azimuth": bpy.props.FloatProperty(
            name="Azimuth",
            default=45.0,
            min=-360.0,
            max=360.0,
            update=_on_camera_prop_update,
        ),
        "elevation": bpy.props.FloatProperty(
            name="Elevation",
            default=ISOMETRIC_ELEVATION,
            min=-85.0,
            max=85.0,
            update=_on_camera_prop_update,
        ),
        "margin": bpy.props.FloatProperty(
            name="Margin",
            default=1.10,
            min=1.0,
            max=3.0,
            update=_on_camera_prop_update,
        ),
        "resolution": bpy.props.IntProperty(
            name="Resolution",
            default=512,
            min=32,
            max=4096,
            update=_on_geometry_prop_update,
        ),
        "output_path": bpy.props.StringProperty(
            name="Output PNG",
            subtype="FILE_PATH",
            default=str(DEFAULT_OUTPUT_DIR / "current_view.png"),
        ),
        "export_ply_path": bpy.props.StringProperty(
            name="Export PLY",
            description="Destination path for exporting the edited PLY point cloud",
            subtype="FILE_PATH",
            default="",
        ),
        "export_apply_transform": bpy.props.BoolProperty(
            name="Apply Target Transform",
            description="Bake target position, rotation, and scale into exported PLY coordinates",
            default=True,
        ),
        "export_apply_cutaway": bpy.props.BoolProperty(
            name="Apply Active Wall Cutaway",
            description="Also exclude walls/ceilings hidden by the active camera cutaway (OFF keeps all non-deleted points)",
            default=False,
        ),
    }

    class PIXELSCENARIO_OT_browse_ply(bpy.types.Operator):
        _pixel_scenario_ui_class = True
        bl_idname = "pixel_scenario.browse_ply"
        bl_label = "Select PLY..."
        bl_description = "Browse and load a target .ply point cloud directly into Blender"

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None))

        def invoke(self, context, event):
            scene = context.scene
            if not _is_active_owned_scene(scene, require_loaded=False):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            start_dir = (
                STATE.ply_path.parent
                if STATE.ply_path is not None and STATE.ply_path.parent.is_dir()
                else (DATASET_DIR / "raw" if (DATASET_DIR / "raw").is_dir() else Path.cwd())
            )
            self.filepath = str(start_dir) + os.sep
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}

        def execute(self, context):
            scene = context.scene
            if not _is_active_owned_scene(scene, require_loaded=False):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            ply_path = Path(bpy.path.abspath(self.filepath)).expanduser()
            ok, msg = _load_ply_into_active_scene(scene, ply_path, reset_offset=True)
            self.report({"INFO"} if ok else {"WARNING"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}

    PIXELSCENARIO_OT_browse_ply.__annotations__ = {
        "filepath": bpy.props.StringProperty(subtype="FILE_PATH", default=""),
        "filter_glob": bpy.props.StringProperty(default="*.ply", options={"HIDDEN"}),
    }

    class PIXELSCENARIO_OT_load_ply(bpy.types.Operator):
        _pixel_scenario_ui_class = True
        bl_idname = "pixel_scenario.load_ply"
        bl_label = "Load PLY"
        bl_description = "Load the .ply point cloud path entered in Target PLY"

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None))

        def execute(self, context):
            scene = context.scene
            if not _is_active_owned_scene(scene, require_loaded=False):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            raw_path = (scene.pixel_scenario.input_ply or "").strip()
            if not raw_path:
                self.report({"WARNING"}, "Informe um arquivo .ply ou clique em 'Select PLY...'.")
                return {"CANCELLED"}
            ply_path = Path(bpy.path.abspath(raw_path)).expanduser()
            ok, msg = _load_ply_into_active_scene(scene, ply_path, reset_offset=True)
            self.report({"INFO"} if ok else {"WARNING"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}

    class PIXELSCENARIO_OT_reset_target_offset(bpy.types.Operator):
        _pixel_scenario_ui_class = True
        bl_idname = "pixel_scenario.reset_target_offset"
        bl_label = "Reset Transform"
        bl_description = "Reset target X/Y/Z position, rotation, and scale without restoring deleted points"

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None)) and STATE.loaded

        def execute(self, context):
            scene = context.scene
            if not _is_active_owned_scene(scene):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            props = scene.pixel_scenario
            STATE.is_updating = True
            try:
                props.target_offset = (0.0, 0.0, 0.0)
                props.target_rotation = (0.0, 0.0, 0.0)
                props.target_scale = (1.0, 1.0, 1.0)
            finally:
                STATE.is_updating = False
            STATE.target_offset = np.zeros(3, dtype=np.float64)
            STATE.target_rotation = np.zeros(3, dtype=np.float64)
            STATE.target_scale = np.ones(3, dtype=np.float64)
            _sync_from_props(scene, force_geometry=False)
            self.report({"INFO"}, "Target transform reset to origin/unit scale.")
            return {"FINISHED"}

    class PIXELSCENARIO_OT_reset_all(bpy.types.Operator):
        _pixel_scenario_ui_class = True
        bl_idname = "pixel_scenario.reset_all"
        bl_label = "Resetar Tudo"
        bl_description = "Restore all manually deleted/edited points and reset position, rotation, scale, and camera"

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None)) and STATE.loaded

        def execute(self, context):
            scene = context.scene
            if not _is_active_owned_scene(scene):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            _cancel_active_timer()
            try:
                if getattr(bpy.context, "mode", "OBJECT") != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass

            props = scene.pixel_scenario
            STATE.points = STATE.orig_points.copy()
            STATE.colors_srgb = STATE.orig_colors_srgb.copy()
            STATE.colors_lin_rgba = STATE.orig_colors_lin_rgba.copy()
            STATE.deleted_mask = np.zeros(len(STATE.orig_points), dtype=bool)
            STATE.points_revision = 0
            STATE.cutaway_attempted = False
            STATE.cutaway = None
            STATE.cutaway_warning = ""
            STATE.target_offset = np.zeros(3, dtype=np.float64)
            STATE.target_rotation = np.zeros(3, dtype=np.float64)
            STATE.target_scale = np.ones(3, dtype=np.float64)
            STATE.last_applied_transform = None

            STATE.is_updating = True
            try:
                props.target_offset = (0.0, 0.0, 0.0)
                props.target_rotation = (0.0, 0.0, 0.0)
                props.target_scale = (1.0, 1.0, 1.0)
                props.azimuth = STATE.initial_azimuth
                props.elevation = STATE.initial_elevation
                props.margin = STATE.initial_margin
                if not (props.export_ply_path or "").strip() and STATE.ply_path is not None:
                    props.export_ply_path = _default_export_ply_path(STATE.ply_path)
            finally:
                STATE.is_updating = False

            _configure_render_settings(
                scene=scene,
                mode=props.mode,
                resolution=props.resolution,
                pixel_size=props.pixel_size,
                engine_pref=STATE.engine,
                samples_override=STATE.samples,
                background=bpy.app.background,
            )
            _, direction, ortho_scale = _update_camera_transform(
                scene=scene,
                azimuth_deg=props.azimuth,
                elevation_deg=props.elevation,
                margin=props.margin,
                mode=props.mode,
                point_size=props.point_size,
                resolution=props.resolution,
                pixel_size=props.pixel_size,
                target_offset=STATE.target_offset,
                target_rotation=STATE.target_rotation,
                target_scale=STATE.target_scale,
            )
            _rebuild_scene_geometry(
                scene=scene,
                mode=props.mode,
                direction=direction,
                ortho_scale=ortho_scale,
                resolution=props.resolution,
                pixel_size=props.pixel_size,
                point_size=props.point_size,
                voxel_size=props.voxel_size if props.voxel_size > 0.0 else None,
                hybrid_base=props.hybrid_base,
                hybrid_point_blend=props.hybrid_point_blend,
                auto_remove_walls=props.auto_remove_walls,
                wall_margin=props.cutaway_wall_margin,
                ceiling_cut=props.cutaway_ceiling_cut,
                remove_floating=not props.cutaway_keep_floating,
                target_offset=STATE.target_offset,
                target_rotation=STATE.target_rotation,
                target_scale=STATE.target_scale,
                sync_edits=False,
            )
            self.report({"INFO"}, f"Resetado: {len(STATE.orig_points):,} pontos originais e transformações restaurados.")
            return {"FINISHED"}

    class PIXELSCENARIO_OT_refresh_cutaway(bpy.types.Operator):
        _pixel_scenario_ui_class = True
        bl_idname = "pixel_scenario.refresh_cutaway"
        bl_label = "Detect / Refresh Walls"
        bl_description = (
            "Sync manual point edits, recompute structural wall/ceiling detection on remaining points, "
            "and apply cutaway for the active camera"
        )

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None)) and STATE.loaded

        def execute(self, context):
            scene = context.scene
            if not _is_active_owned_scene(scene):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            _sync_user_edits_from_scene(scene, exit_edit_mode=True)
            props = scene.pixel_scenario
            offset = _get_target_offset(props)
            rot = _get_target_rotation(props)
            scl = _get_target_scale(props)
            direction, ortho_scale = _camera_direction_and_scale(scene, props)

            _rebuild_scene_geometry(
                scene=scene,
                mode=props.mode,
                direction=direction,
                ortho_scale=ortho_scale,
                resolution=props.resolution,
                pixel_size=props.pixel_size,
                point_size=props.point_size,
                voxel_size=props.voxel_size if props.voxel_size > 0.0 else None,
                hybrid_base=props.hybrid_base,
                hybrid_point_blend=props.hybrid_point_blend,
                auto_remove_walls=props.auto_remove_walls,
                wall_margin=props.cutaway_wall_margin,
                ceiling_cut=props.cutaway_ceiling_cut,
                remove_floating=not props.cutaway_keep_floating,
                target_offset=offset,
                target_rotation=rot,
                target_scale=scl,
                sync_edits=False,
                force_redetect_cutaway=bool(props.auto_remove_walls),
            )
            if not props.auto_remove_walls:
                self.report(
                    {"INFO"},
                    f"Auto Remove Walls is disabled; synced edits and refreshed geometry ({STATE.last_kept_count:,} points).",
                )
            elif STATE.cutaway is not None:
                self.report(
                    {"INFO"},
                    f"Detected {len(STATE.cutaway.walls)} wall(s), {len(STATE.cutaway.ceilings)} ceiling(s), "
                    f"{len(STATE.cutaway.floors)} floor(s); displaying {STATE.last_kept_count:,} points.",
                )
            else:
                reason = STATE.cutaway_warning or "no structural walls detected"
                self.report(
                    {"WARNING"},
                    f"Wall detection fallback ({reason}); displaying {STATE.last_kept_count:,} points.",
                )
            return {"FINISHED"}

    class PIXELSCENARIO_OT_export_ply(bpy.types.Operator):
        _pixel_scenario_ui_class = True
        bl_idname = "pixel_scenario.export_ply"
        bl_label = "Export Edited PLY"
        bl_description = "Sync manual edits and export the edited point cloud as a binary PLY file"

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None)) and STATE.loaded

        def execute(self, context):
            scene = context.scene
            ok, msg = _export_edited_ply(scene)
            self.report({"INFO"} if ok else {"WARNING"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}

    class PIXELSCENARIO_OT_export_ply_as(bpy.types.Operator):
        _pixel_scenario_ui_class = True
        bl_idname = "pixel_scenario.export_ply_as"
        bl_label = "Export PLY As..."
        bl_description = "Choose a destination path and export the edited point cloud as a binary PLY file"

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None)) and STATE.loaded

        def invoke(self, context, event):
            scene = context.scene
            if not _is_active_owned_scene(scene):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            props = scene.pixel_scenario
            raw_dest = (props.export_ply_path or "").strip()
            if raw_dest:
                prefill = Path(bpy.path.abspath(raw_dest)).expanduser()
            else:
                prefill = Path(_default_export_ply_path(STATE.ply_path))
            self.filepath = str(prefill)
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}

        def execute(self, context):
            scene = context.scene
            if not _is_active_owned_scene(scene):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            dest = Path(bpy.path.abspath(self.filepath)).expanduser()
            ok, msg = _export_edited_ply(scene, destination=dest)
            self.report({"INFO"} if ok else {"WARNING"}, msg)
            return {"FINISHED"} if ok else {"CANCELLED"}

    PIXELSCENARIO_OT_export_ply_as.__annotations__ = {
        "filepath": bpy.props.StringProperty(subtype="FILE_PATH", default=""),
        "filter_glob": bpy.props.StringProperty(default="*.ply", options={"HIDDEN"}),
    }

    class PIXELSCENARIO_OT_render_current(bpy.types.Operator):
        _pixel_scenario_ui_class = True
        bl_idname = "pixel_scenario.render_current"
        bl_label = "Render Current View"
        bl_description = "Render the current camera view to the configured output PNG path"

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None)) and STATE.loaded

        def execute(self, context):
            scene = context.scene
            if not _is_active_owned_scene(scene):
                self.report({"WARNING"}, "Active scene is not a Pixel Scenario renderer scene.")
                return {"CANCELLED"}
            if scene.camera is None:
                self.report({"WARNING"}, "No active camera in scene; cannot render.")
                return {"CANCELLED"}
            # Flush any manual Edit Mode deletions/moves and G/R/S transforms before rendering.
            prev_revision = STATE.points_revision
            _sync_user_edits_from_scene(scene, exit_edit_mode=True)
            points_edited = STATE.points_revision != prev_revision

            props = scene.pixel_scenario
            offset = _get_target_offset(props)
            rot = _get_target_rotation(props)
            scl = _get_target_scale(props)
            out_path = Path(bpy.path.abspath(props.output_path)).expanduser()
            if out_path.suffix.lower() != ".png":
                out_path = out_path.with_suffix(".png")
            _, direct_grid = _configure_render_settings(
                scene=scene,
                mode=props.mode,
                resolution=props.resolution,
                pixel_size=props.pixel_size,
                engine_pref=STATE.engine,
                samples_override=STATE.samples,
                background=bpy.app.background,
            )
            direction, ortho_scale = _camera_direction_and_scale(scene, props)
            cur_sig = (
                props.mode,
                scene.render.engine,
                int(props.resolution),
                int(props.pixel_size),
                round(float(props.point_size), 4),
                round(float(ortho_scale), 6),
                round(float(props.voxel_size or 0.0), 6),
                props.hybrid_base,
                round(float(props.hybrid_point_blend), 4),
                bool(props.auto_remove_walls),
                round(float(props.cutaway_wall_margin), 6),
                round(float(props.cutaway_ceiling_cut), 6),
                not bool(props.cutaway_keep_floating),
                int(STATE.points_revision),
                id(STATE.cutaway) if props.auto_remove_walls else 0,
            )
            dir_changed = STATE.last_cam_dir is None or _direction_angle_deg(STATE.last_cam_dir, direction) >= 1.0
            if (
                points_edited
                or STATE.last_geo_signature != cur_sig
                or (
                    dir_changed
                    and (
                        props.auto_remove_walls
                        or props.mode == "hybrid"
                        or scene.render.engine == "BLENDER_WORKBENCH"
                    )
                )
            ):
                _rebuild_scene_geometry(
                    scene=scene,
                    mode=props.mode,
                    direction=direction,
                    ortho_scale=ortho_scale,
                    resolution=props.resolution,
                    pixel_size=props.pixel_size,
                    point_size=props.point_size,
                    voxel_size=props.voxel_size if props.voxel_size > 0.0 else None,
                    hybrid_base=props.hybrid_base,
                    hybrid_point_blend=props.hybrid_point_blend,
                    auto_remove_walls=props.auto_remove_walls,
                    wall_margin=props.cutaway_wall_margin,
                    ceiling_cut=props.cutaway_ceiling_cut,
                    remove_floating=not props.cutaway_keep_floating,
                    target_offset=offset,
                    target_rotation=rot,
                    target_scale=scl,
                    sync_edits=False,
                )
            else:
                _apply_target_transform_to_geometry(scene, offset, rot, scl)
            _render_to_png(
                scene=scene,
                output_path=out_path,
                mode=props.mode,
                resolution=props.resolution,
                pixel_size=props.pixel_size,
                palette_size=props.palette_size,
                direct_grid=direct_grid,
                apply_palette=STATE.palette_size_explicit,
            )
            self.report({"INFO"}, f"Rendered: {out_path}")
            return {"FINISHED"}

    class VIEW3D_PT_pixel_scenario(bpy.types.Panel):
        _pixel_scenario_ui_class = True
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Pixel Scenario"
        bl_label = "Pixel Scenario"

        @classmethod
        def poll(cls, context):
            return _is_owned_scene(getattr(context, "scene", None))

        def draw(self, context):
            layout = self.layout
            props = context.scene.pixel_scenario

            src_box = layout.box()
            src_box.label(text="Target Point Cloud")
            src_box.prop(props, "input_ply", text="")
            src_row = src_box.row(align=True)
            src_row.operator("pixel_scenario.browse_ply", icon="FILEBROWSER")
            src_row.operator("pixel_scenario.load_ply", icon="IMPORT")
            if STATE.loaded and STATE.ply_path is not None:
                src_box.label(text=f"PLY: {STATE.ply_path.name}")
                src_box.label(text=f"Points: {STATE.last_kept_count:,} / {len(STATE.orig_points):,}")
                n_deleted = int(STATE.deleted_mask.sum()) if len(STATE.deleted_mask) else 0
                if n_deleted > 0:
                    src_box.label(text=f"Deleted manually: {n_deleted:,}", icon="TRASH")
                if props.auto_remove_walls:
                    if STATE.cutaway is not None:
                        src_box.label(text=f"Walls: {len(STATE.cutaway.walls)} | Ceilings: {len(STATE.cutaway.ceilings)}")
                    elif STATE.cutaway_warning:
                        src_box.label(text="Cutaway: fallback (no walls)", icon="INFO")
            else:
                src_box.label(text="Select a .ply file above to start", icon="INFO")

            col = layout.column(align=True)
            col.prop(props, "mode")
            if props.mode == "hybrid":
                col.prop(props, "hybrid_base")
                col.prop(props, "hybrid_point_blend")
            if props.mode in ("default", "pixel", "hybrid"):
                col.prop(props, "point_size")
            if props.mode in ("voxel", "hybrid"):
                col.prop(props, "voxel_size")

            wall_box = layout.box()
            wall_box.prop(props, "auto_remove_walls")
            if props.auto_remove_walls:
                wall_box.prop(props, "cutaway_wall_margin")
                wall_box.prop(props, "cutaway_ceiling_cut")
                wall_box.prop(props, "cutaway_keep_floating")
            wall_box.operator("pixel_scenario.refresh_cutaway", icon="FILE_REFRESH")

            px_box = layout.box()
            px_box.label(text="Pixelation & Output")
            px_box.prop(props, "pixel_size")
            px_box.prop(props, "palette_size")
            px_box.prop(props, "resolution")

            cam_box = layout.box()
            cam_box.label(text="Camera & Target Transform")
            cam_box.prop(props, "azimuth")
            cam_box.prop(props, "elevation")
            cam_box.prop(props, "margin")
            pos_col = cam_box.column(align=True)
            pos_col.enabled = STATE.loaded
            pos_col.prop(props, "target_offset")
            pos_col.prop(props, "target_rotation")
            pos_col.prop(props, "target_scale")
            rst_row = pos_col.row(align=True)
            rst_row.operator("pixel_scenario.reset_target_offset", icon="OBJECT_ORIGIN")
            rst_row.operator("pixel_scenario.reset_all", icon="LOOP_BACK")

            exp_box = layout.box()
            exp_box.label(text="Export Edited PLY")
            exp_col = exp_box.column(align=True)
            exp_col.enabled = STATE.loaded
            exp_col.prop(props, "export_ply_path", text="")
            exp_col.prop(props, "export_apply_transform")
            cut_row = exp_col.row()
            cut_row.enabled = props.auto_remove_walls or props.export_apply_cutaway
            cut_row.prop(props, "export_apply_cutaway")
            exp_row = exp_col.row(align=True)
            exp_row.operator("pixel_scenario.export_ply", icon="EXPORT")
            exp_row.operator("pixel_scenario.export_ply_as", icon="FILE_FOLDER")

            ren_box = layout.box()
            ren_box.prop(props, "output_path")
            ren_box.operator("pixel_scenario.render_current", icon="RENDER_STILL")

    _UI_CLASSES = (
        PixelScenarioProperties,
        PIXELSCENARIO_OT_browse_ply,
        PIXELSCENARIO_OT_load_ply,
        PIXELSCENARIO_OT_reset_target_offset,
        PIXELSCENARIO_OT_reset_all,
        PIXELSCENARIO_OT_refresh_cutaway,
        PIXELSCENARIO_OT_export_ply,
        PIXELSCENARIO_OT_export_ply_as,
        PIXELSCENARIO_OT_render_current,
        VIEW3D_PT_pixel_scenario,
    )

    def _register_ui_and_handlers() -> None:
        reg = _get_runtime_registry()
        # Cancel any prior trailing timer from an earlier session/reload/namespace.
        _cancel_active_timer()
        reg["active_session_id"] = uuid.uuid4().hex
        STATE.session_id = reg["active_session_id"]

        # Remove any previously registered Pixel Scenario handlers (safe across reload & fresh modules).
        handlers = bpy.app.handlers.depsgraph_update_post
        for fn in list(handlers):
            if getattr(fn, "_pixel_scenario_handler", False) or getattr(fn, "__name__", "") == "_camera_depsgraph_watcher":
                handlers.remove(fn)

        # Delete the Scene pointer property BEFORE unregistering prior PropertyGroup classes.
        if hasattr(bpy.types.Scene, "pixel_scenario"):
            try:
                del bpy.types.Scene.pixel_scenario
            except Exception:
                pass

        # Unregister exact previous class objects in reverse order (including PixelScenarioProperties).
        seen_unreg: set[type] = set()
        for prev_cls in reversed(tuple(reg.get("registered_classes", ()))):
            seen_unreg.add(prev_cls)
            if getattr(prev_cls, "is_registered", False):
                try:
                    bpy.utils.unregister_class(prev_cls)
                except Exception:
                    pass

        # Fallback sweep for any tagged or named Pixel Scenario classes still registered.
        for base in (bpy.types.Panel, bpy.types.Operator, bpy.types.PropertyGroup):
            for sub in list(base.__subclasses__()):
                if sub in seen_unreg:
                    continue
                if getattr(sub, "_pixel_scenario_ui_class", False) or sub.__name__ == "PixelScenarioProperties":
                    if getattr(sub, "is_registered", False):
                        try:
                            bpy.utils.unregister_class(sub)
                        except Exception:
                            pass

        for cls in _UI_CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.pixel_scenario = bpy.props.PointerProperty(type=PixelScenarioProperties)
        reg["registered_classes"] = _UI_CLASSES
        handlers.append(_camera_depsgraph_watcher)

    def _populate_props_from_args(
        scene,
        args: argparse.Namespace,
        output_dir: Path,
        displayed_azimuth: float | None = None,
    ) -> None:
        STATE.is_updating = True
        try:
            props = scene.pixel_scenario
            props.input_ply = str(STATE.ply_path) if STATE.ply_path is not None else ""
            offset = tuple(float(v) for v in getattr(args, "target_offset", (0.0, 0.0, 0.0)))
            scale = tuple(float(v) for v in getattr(args, "target_scale", (1.0, 1.0, 1.0)))
            props.target_offset = offset
            props.target_rotation = (0.0, 0.0, 0.0)
            props.target_scale = scale
            props.mode = args.mode
            props.auto_remove_walls = bool(args.auto_remove_walls)
            props.cutaway_wall_margin = float(args.cutaway_wall_margin)
            props.cutaway_ceiling_cut = float(args.cutaway_ceiling_cut)
            props.cutaway_keep_floating = bool(args.cutaway_keep_floating)
            props.pixel_size = int(args.pixel_size)
            props.palette_size = int(args.palette_size)
            props.point_size = float(args.point_size)
            props.voxel_size = float(args.voxel_size) if args.voxel_size is not None else 0.0
            props.hybrid_base = args.hybrid_base
            props.hybrid_point_blend = float(args.hybrid_point_blend)
            props.azimuth = float(displayed_azimuth if displayed_azimuth is not None else args.azimuth)
            props.elevation = float(args.elevation)
            props.margin = float(args.margin)
            props.resolution = int(args.resolution)
            stem = STATE.ply_path.stem if STATE.ply_path else "render"
            props.output_path = str(output_dir / f"{stem}_current.png")
            props.export_ply_path = _default_export_ply_path(STATE.ply_path) if STATE.ply_path is not None else ""
        finally:
            STATE.is_updating = False

    def _configure_gui_viewport(force_camera_view: bool = True) -> None:
        """Frame 3D Viewports to Camera View and enable rich shading when running in GUI mode."""
        if bpy.app.background:
            return
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D":
                            if force_camera_view:
                                space.region_3d.view_perspective = "CAMERA"
                            space.shading.type = "MATERIAL"
                            space.show_region_ui = True

    def render_single_scene_in_blender(
        ply_path: Path,
        output_dir: Path | None,
        args: argparse.Namespace,
        should_render: bool,
    ) -> list[Path]:
        """Load one PLY into a dedicated Blender scene, build geometry, optionally render & save .blend."""
        t_start = time.perf_counter()
        # Validate and read PLY BEFORE touching any Blender scenes, objects, or state.
        points, colors_srgb = load_ply_point_cloud(ply_path)

        # Cancel any pending trailing camera timer from a prior model before mutating scene state.
        _cancel_active_timer()
        scene = _get_or_create_renderer_scene()
        _populate_scene_state(scene, ply_path, points, colors_srgb, args)

        # Deduplicate angles while preserving order.
        unique_angles: list[float] = []
        seen_angles: set[float] = set()
        for ang in args.angles:
            if ang not in seen_angles:
                seen_angles.add(ang)
                unique_angles.append(float(ang))

        displayed_az = (args.azimuth % 360.0 + unique_angles[0] % 360.0) % 360.0
        effective_out = output_dir if output_dir is not None else DEFAULT_OUTPUT_DIR
        _populate_props_from_args(scene, args, effective_out, displayed_azimuth=displayed_az)

        _, direct_grid = _configure_render_settings(
            scene=scene,
            mode=args.mode,
            resolution=args.resolution,
            pixel_size=args.pixel_size,
            engine_pref=args.engine,
            samples_override=args.samples,
            background=bpy.app.background,
        )

        if args.auto_remove_walls:
            _ensure_cutaway_model(
                wall_margin=args.cutaway_wall_margin,
                ceiling_cut=args.cutaway_ceiling_cut,
                remove_floating=not args.cutaway_keep_floating,
            )

        rendered_files: list[Path] = []
        if not should_render:
            # Build interactive view at initial displayed angle (base azimuth + first angle).
            _, direction, ortho_scale = _update_camera_transform(
                scene=scene,
                azimuth_deg=displayed_az,
                elevation_deg=args.elevation,
                margin=args.margin,
                mode=args.mode,
                point_size=args.point_size,
                resolution=args.resolution,
                pixel_size=args.pixel_size,
            )
            _rebuild_scene_geometry(
                scene=scene,
                mode=args.mode,
                direction=direction,
                ortho_scale=ortho_scale,
                resolution=args.resolution,
                pixel_size=args.pixel_size,
                point_size=args.point_size,
                voxel_size=args.voxel_size,
                hybrid_base=args.hybrid_base,
                hybrid_point_blend=args.hybrid_point_blend,
                auto_remove_walls=args.auto_remove_walls,
                wall_margin=args.cutaway_wall_margin,
                ceiling_cut=args.cutaway_ceiling_cut,
                remove_floating=not args.cutaway_keep_floating,
                sync_edits=False,
            )
            _configure_gui_viewport()
        else:
            effective_out.mkdir(parents=True, exist_ok=True)
            built_static_geometry = False
            needs_view_rebuild = (
                (args.auto_remove_walls and STATE.cutaway is not None)
                or args.mode == "hybrid"
                or (scene.render.engine == "BLENDER_WORKBENCH" and args.mode in ("default", "pixel"))
            )
            last_az = displayed_az
            for idx, angle in enumerate(unique_angles):
                az = (args.azimuth % 360.0 + angle % 360.0) % 360.0
                last_az = az
                _, direction, ortho_scale = _update_camera_transform(
                    scene=scene,
                    azimuth_deg=az,
                    elevation_deg=args.elevation,
                    margin=args.margin,
                    mode=args.mode,
                    point_size=args.point_size,
                    resolution=args.resolution,
                    pixel_size=args.pixel_size,
                )
                if needs_view_rebuild or not built_static_geometry:
                    _rebuild_scene_geometry(
                        scene=scene,
                        mode=args.mode,
                        direction=direction,
                        ortho_scale=ortho_scale,
                        resolution=args.resolution,
                        pixel_size=args.pixel_size,
                        point_size=args.point_size,
                        voxel_size=args.voxel_size,
                        hybrid_base=args.hybrid_base,
                        hybrid_point_blend=args.hybrid_point_blend,
                        auto_remove_walls=args.auto_remove_walls,
                        wall_margin=args.cutaway_wall_margin,
                        ceiling_cut=args.cutaway_ceiling_cut,
                        remove_floating=not args.cutaway_keep_floating,
                        sync_edits=False,
                    )
                    built_static_geometry = True

                angle_label = _format_angle_label(angle)
                out_png = effective_out / f"{ply_path.stem}_Angulo {angle_label}.png"
                t_ang = time.perf_counter()
                _render_to_png(
                    scene=scene,
                    output_path=out_png,
                    mode=args.mode,
                    resolution=args.resolution,
                    pixel_size=args.pixel_size,
                    palette_size=args.palette_size,
                    direct_grid=direct_grid,
                    apply_palette=STATE.palette_size_explicit,
                )
                rendered_files.append(out_png)
                print(
                    f"[Pixel Scenario] ({idx + 1}/{len(unique_angles)}) {out_png} "
                    f"[{args.mode}, {time.perf_counter() - t_ang:.2f}s]",
                    flush=True,
                )
            _populate_props_from_args(scene, args, effective_out, displayed_azimuth=last_az)
            _configure_gui_viewport()

        if args.save_blend is not None:
            blend_path = args.save_blend.expanduser().resolve()
            blend_path.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
            print(f"[Pixel Scenario] Arquivo .blend salvo em: {blend_path}", flush=True)

        print(
            f"[Pixel Scenario] Cena '{ply_path.name}' concluída em {time.perf_counter() - t_start:.2f}s "
            f"(motor: {scene.render.engine}, modo: {args.mode}).",
            flush=True,
        )
        return rendered_files

    def run_inside_blender(argv: Sequence[str]) -> int:
        try:
            args = parse_and_validate_args(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (1 if exc.code else 0)
            return code

        _register_ui_and_handlers()
        is_bg = bool(bpy.app.background)
        if is_bg:
            should_render = not args.no_render
            out_dir = args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT_DIR
        else:
            # In GUI mode: render only when --output-dir is given (and --no-render is not set),
            # then keep Blender open for interactive inspection.
            should_render = (args.output_dir is not None) and (not args.no_render)
            out_dir = args.output_dir

        if args.input_dir is None:
            if args.input is None:
                # GUI opened without --input: prepare an empty PixelScenario scene with the N-Panel open.
                _cancel_active_timer()
                scene = _get_or_create_renderer_scene()
                _initialize_empty_gui_scene(scene, args)
                print(
                    "[Pixel Scenario] Blender aberto sem PLY inicial. Use o painel 'Pixel Scenario' "
                    "(barra lateral N → Select PLY...) para escolher o point cloud alvo.",
                    flush=True,
                )
                return 0
            try:
                render_single_scene_in_blender(args.input, out_dir, args, should_render=should_render)
            except (OSError, RuntimeError, ValueError) as err:
                print(f"[Pixel Scenario] Falha em {args.input}: {err}", file=sys.stderr, flush=True)
                return 1
            return 0

        ply_files = sorted(
            p for p in args.input_dir.rglob("*") if p.suffix.lower() == ".ply" and p.is_file()
        )
        if not ply_files:
            print(f"Nenhum arquivo PLY encontrado em {args.input_dir}", file=sys.stderr)
            return 1

        base_out = out_dir if out_dir is not None else DEFAULT_OUTPUT_DIR
        failures = 0
        for idx, ply_path in enumerate(ply_files, start=1):
            rel = ply_path.relative_to(args.input_dir)
            scene_out = base_out / rel.parent
            print(f"[Pixel Scenario] Lote ({idx}/{len(ply_files)}): {rel}", flush=True)
            try:
                scene_args = argparse.Namespace(**vars(args))
                scene_args.save_blend = (
                    (args.save_blend / rel.with_suffix(".blend"))
                    if (args.save_blend is not None and len(ply_files) > 1)
                    else args.save_blend
                )
                render_single_scene_in_blender(ply_path, scene_out, scene_args, should_render=should_render)
            except (OSError, RuntimeError, ValueError) as err:
                print(f"[Pixel Scenario] Falha em {rel}: {err}", file=sys.stderr, flush=True)
                failures += 1

        if failures:
            print(f"[Pixel Scenario] {failures} de {len(ply_files)} cenas falharam.", file=sys.stderr)
            return 1
        return 0


def _extract_blender_script_args(argv: Sequence[str]) -> list[str]:
    if "--" in argv:
        idx = argv.index("--")
        return list(argv[idx + 1 :])
    return []


def main() -> int:
    if IN_BLENDER:
        script_args = _extract_blender_script_args(sys.argv)
        code = run_inside_blender(script_args)
        if bpy.app.background and code != 0:
            sys.exit(code)
        if bpy.app.background and ("--help" in script_args or "-h" in script_args):
            sys.exit(0)
        return code

    # Outside Blender: validate args cleanly and launch Blender.
    raw_argv = list(sys.argv[1:])
    args = parse_and_validate_args(raw_argv)
    return launch_blender_subprocess(raw_argv, args)


if __name__ == "__main__":
    rc = main()
    if not IN_BLENDER:
        sys.exit(rc)
