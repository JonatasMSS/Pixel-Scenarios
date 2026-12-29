"""Run python scripts/sintetico.py with Blender on PATH and PyVista installed."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np

CACHE = Path.home() / ".cache/pixel-replica"
OUT = Path(__file__).resolve().parents[1] / "dataset/raw/sintetico"
URL = "https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset/resolve/3e8c7fe5759f64bfcbc3882f9cdf6de97f82a06d/objects/frl_apartment_"
ASSETS = (
    "sofa",
    "chair_01",
    "indoor_plant_01",
    "stool_02",
    "beanbag",
    "lamp_01",
    "basket",
    "knifeblock",
    "small_appliance_01",
    "pan_01",
    "indoor_plant_02",
    "bike_01",
    "chair_04",
    "handbag",
)
WHITE, BLACK, METAL = (235, 232, 221), (42, 45, 48), (170, 178, 183)


def depth_test(points, origin):
    # Angular depth bins approximate the closest surface along each scan ray.
    ray = np.asarray(origin, dtype="f4") - points
    dist = np.linalg.norm(ray, axis=1)
    ray /= dist[:, None]
    az = np.arctan2(ray[:, 1], ray[:, 0])
    el = np.arcsin(ray[:, 2])
    key = ((az + np.pi) * 90).astype(int) * 300 + ((el + np.pi / 2) * 90).astype(int)
    depth = np.full(170000, np.inf)
    np.minimum.at(depth, key, dist)
    return ray, dist, dist - depth[key] < 0.04 + 0.034 * dist


def reading_gaps(points, normals, quality, width, depth):
    """Correlated dropouts on broad surfaces, strongest at poor incidence."""
    rng = np.random.default_rng(round(1000 * width + 10000 * depth))

    # Sample two scales of smooth noise. Normalizing the weights avoids a
    # periodic concentration of gaps at the corners of the lattice.
    def field(scale):
        coords = (points - points.min(axis=0)) / scale
        cells = coords.astype(np.int32)
        frac = coords - cells
        grid = rng.standard_normal(cells.max(axis=0) + 2)
        value = np.zeros(len(points))
        weight2 = np.zeros(len(points))
        for corner in np.ndindex(2, 2, 2):
            w = np.prod(np.where(corner, frac, 1 - frac), axis=1)
            value += grid[tuple((cells + corner).T)] * w
            weight2 += w * w
        return value / np.sqrt(weight2)

    x, y, z = points.T
    shell = (z < 0.003) | (x < 0.045) | (y > depth - 0.005)
    flat = np.max(np.abs(normals), axis=1) > 0.995
    loss = 0.95 * field((0.21, 0.18, 0.13)) + 0.31 * field((0.05, 0.05, 0.04))
    threshold = np.where(shell, 1.53, 2.09) + 0.52 * quality
    return flat & (loss > threshold)


def scan(samples, width, depth, rng):
    p, rgb, n = np.hsplit(samples, 3)

    quality = np.zeros(len(p))
    for x, y, h in (
        (0.35, -0.19, 1.3),
        (1.19, 0.32, 1.47),
        (1.14, 0.91, 1.69),
        (0.15, 0.12, 1.65),
        (0.86, 0.09, 1.65),
        (0.16, 0.72, 1.68),
        (0.88, 0.81, 1.72),
        (0.48, 0.39, 1.79),
        (0.78, 0.47, 1.67),
        (0.51, 0.71, 1.57),
    ):
        ray, dist, visible = depth_test(p, [width * x, depth * y, h])
        incidence = np.clip(np.sum(ray * n, axis=1), 0, 1)
        quality = np.maximum(
            quality,
            visible * (incidence > 0) * (0.28 + 0.72 * incidence) / (1 + 0.14 * dist),
        )
    # Sparse returns on upward faces from a high pass and on the backs of
    # furnishings exposed when the viewer removes an adjacent wall.
    high = (n[:, 2] > 0.92) & (p[:, 2] > 1.60)
    backs = ((n[:, 1] > 0.95) & (p[:, 1] > depth - 0.32)) | (
        (n[:, 0] < -0.95) & (p[:, 0] < 0.32)
    )
    quality[high | backs] = np.maximum(quality[high | backs], 0.12)
    # Diffuse fill plus two broad sources, with occlusion for contact shadows.
    light = 0.29 + 0.08 * np.clip(p[:, 2], 0, 1)
    for x, y, h, power in ((0.93, 0.12, 2.47, 0.61), (0.46, 0.64, 2.68, 0.47)):
        ray, dist, visible = depth_test(p, [width * x, depth * y, h])
        light += (
            power
            * visible
            * np.maximum(0, np.sum(ray * n, axis=1))
            / (0.72 + 0.047 * dist**2)
        )
    rgb *= light[:, None]
    rgb = np.minimum(rgb, 185 + 63 * np.tanh(np.maximum(rgb - 185, 0) / 72))
    rgb = 248 * (np.maximum(rgb, 0) / 248) ** 1.31
    dark = rgb.mean(1) < 65
    keep = rng.random(len(p)) < np.where(quality > 0, 0.73 + 0.32 * quality, 0.0) * (
        1 - 0.18 * dark
    )
    sigma = 0.003 + 0.0045 * (1 - quality[keep])
    sigma[rng.random(len(sigma)) < 0.006] *= 2
    xyz = p[keep] + rng.normal(size=(len(sigma), 3)) * sigma[:, None]
    measured = np.c_[xyz, rgb[keep] + rng.normal(0, 3, (len(xyz), 1))]
    gaps = reading_gaps(p[keep], n[keep], quality[keep], width, depth)
    return measured[~gaps]


def generate(folder, selected):
    import bmesh
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    models = {}
    for name in ASSETS:
        bpy.ops.import_scene.gltf(filepath=str(CACHE / f"{name}.glb"))
        objects = [o for o in bpy.context.selected_objects if o.type == "MESH"]
        bpy.context.view_layer.objects.active = objects[0]
        if len(objects) > 1:
            bpy.ops.object.join()
        obj = objects[0]
        mesh = obj.data
        mesh.transform(obj.matrix_world)
        mesh.calc_loop_triangles()
        v = np.array([vert.co for vert in mesh.vertices])
        v = (v - v.min(0)) / np.ptp(v, axis=0)
        # Face the open side (-Y). Stool and plant have no backrest.
        if name in ("sofa", "chair_01", "chair_04"):
            back = v[v[:, 2] > 0.7]
            if back[:, 1].mean() < 0.5:
                v[:, :2] = 1 - v[:, :2]
            assert v[v[:, 2] > 0.7, 1].mean() > 0.5
        faces = [t.vertices[:] for t in mesh.loop_triangles]
        uv = np.array([loop.uv for loop in mesh.uv_layers.active.data])
        uv = uv[[t.loops[:] for t in mesh.loop_triangles]]
        # Each of the pinned assets has one sRGB base-color atlas.
        image = next(
            node.image
            for node in mesh.materials[0].node_tree.nodes
            if node.type == "TEX_IMAGE"
        )
        pixels = np.empty(len(image.pixels), dtype="f4")
        image.pixels.foreach_get(pixels)
        linear = pixels.reshape(*image.size[::-1], 4)[:, :, :3]
        atlas = 255 * np.where(
            linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
        )
        models[name] = (v[faces], uv, atlas)

    def part(x, y, z, w, d, h, color, shape="box", radius=0.009):
        # Coordinates are the horizontal centre and bottom of the piece in metres.
        size = np.array([w, d, h])
        if shape in models:
            geom, uv, atlas = models[shape]
            triangles = geom * size
        else:
            bm = bmesh.new()
            if shape in ("box", "glass", "rug", "tile"):
                bmesh.ops.create_cube(bm, size=1)
            else:
                bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.5)
            for vert in bm.verts:
                vert.co = tuple((np.array(vert.co) + 0.5) * size)
            if shape in ("box", "glass", "rug", "tile"):
                bmesh.ops.bevel(
                    bm,
                    geom=list(bm.edges),
                    offset=min(radius, size.min() * 0.42),
                    segments=3,
                    affect="EDGES",
                )
            triangles = np.array(
                [[v.vert.co for v in tri] for tri in bm.calc_loop_triangles()]
            )
            bm.free()
        a, b, c = triangles.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal, axis=1) * 0.5
        idx = rng.choice(len(a), round(area.sum() * 6700), p=area / area.sum())
        u, v = np.sort(rng.random((2, len(idx), 1)), axis=0)
        p = a[idx] * u + b[idx] * (v - u) + c[idx] * (1 - v) + [x - w / 2, y - d / 2, z]
        n = normal[idx] / (2 * area[idx, None])
        if shape in models:
            tex = np.einsum("ij,ijk->ik", np.hstack([u, v - u, 1 - v]), uv[idx])
            tx, ty = ((tex % 1) * atlas.shape[1::-1]).astype(int).T
            rgb = atlas[ty, tx].astype(float)
        else:
            rgb = np.tile(np.array(color, float), (len(p), 1))
        if shape == "rug":
            a, b = np.abs(p[:, 0] - x), np.abs(p[:, 1] - y)
            border = np.minimum(w / 2 - a, d / 2 - b)
            rgb[(border < 0.075) | ((border > 0.11) & (border < 0.14))] = WHITE
            motif = ((a + b) % 0.33 < 0.059) & (border > 0.18)
            rgb[motif] = gold
        if shape == "tile" or (color == wall and k >= 2):
            uv = p[:, [1 if w < d else 0, 2]] if shape != "tile" else p[:, :2]
            joint = np.min(uv % 0.33, axis=1) < 0.009
            rgb[joint] *= 0.48
            if shape != "tile":
                rgb[(p[:, 2] > 0.98) & (p[:, 2] < 1.12)] = accent
        if z < 0:
            joint = np.min(p[:, :2] % (0.45, 0.60)[i % 2], axis=1) < 0.005
            rgb[joint] *= 0.68
        if color == wood:
            rgb += 7 * np.sin(180 * p[:, 2:3] + 5 * np.sin(8 * p[:, 0:1]))
        keep = (
            (p[:, 2] >= -0.0001)
            & (p[:, 0] >= 0.0399)
            & (p[:, 1] <= D + 0.0001 if color != sky else True)
        )
        # Do not scan through the outside faces of the structural shell.
        if color == wall:
            keep &= (p[:, 0] > 0.04 - 0.00001) & (p[:, 1] <= D + 0.00001)
        if shape == "glass":
            keep &= rng.random(len(p)) < 0.025
        chunks.append(np.c_[p, rgb, n][keep].astype("f4"))

    def oval(x, y, z, w, d, h, c):
        part(x, y, z, w, d, h, c, "oval")

    def plant(x, y, z=0, h=1.42):
        part(
            x,
            y,
            z,
            h * 0.44,
            h * 0.42,
            h,
            green,
            ("indoor_plant_01", "indoor_plant_02")[i % 2],
        )

    def rug(x, y, w, d):
        part(x, y, 0.005, w, d, 0.018, accent, "rug")

    def window(x, z=1.04):
        # Recessed opening, painted aluminium frames and gathered curtains.
        part(x, D + 0.025, z, 2 * half, 0.025, pane, sky)
        for dx in (-half, 0, half):
            part(x + dx, D - 0.035, z, 0.055, 0.09, pane + 0.02, WHITE)
        for dz in (0, pane / 2, pane - 0.01):
            part(x, D - 0.035, z + dz, 2 * half + 0.06, 0.09, 0.046, WHITE)
        part(x, D - 0.08, z - 0.065, 2 * half + 0.16, 0.19, 0.065, wood)
        if k < 2:
            part(x, D - 0.13, 2.36, 2.25, 0.045, 0.05, wood)
            for side in (-1, 1):
                for j in range(6):
                    part(
                        x + side * (0.74 + j * 0.06),
                        D - 0.10 - 0.035 * (j % 2),
                        1.19 if k == 1 else 0.43,
                        0.068,
                        0.075,
                        1.17 if k == 1 else 1.93,
                        [(247, 207, 140), WHITE, (208, 155, 134)][i],
                        radius=0.03,
                    )

    def table(x, y, w, d, h):
        part(x, y, h - 0.065, w, d, 0.065, wood, radius=0.03)
        for a in (-1, 1):
            for b in (-1, 1):
                part(
                    x + a * (w / 2 - 0.08),
                    y + b * (d / 2 - 0.08),
                    0,
                    0.065,
                    0.065,
                    h - 0.065,
                    wood,
                )

    def books(x, y, z, n=5):
        for j in range(n):
            part(
                x + 0.078 * j,
                y,
                z,
                0.07,
                0.21,
                0.24 + 0.04 * (j % 3),
                palette[j % len(palette)],
            )

    def fruit(x, y, z):
        oval(x, y, z, 0.47, 0.44, 0.13, WHITE)
        for j in range(6):
            a = j * np.pi / 3
            oval(
                x + 0.126 * np.cos(a),
                y + 0.126 * np.sin(a),
                z + 0.082,
                0.125,
                0.125,
                0.135,
                (gold, red, green)[j % 3],
            )
        oval(x, y, z + 0.105, 0.16, 0.16, 0.16, gold)

    def drawers(x, y, w, d, h, count):
        part(x, y, 0.06, w, d, h - 0.06, wood)
        for j in range(count):
            step = (h - 0.1) / count
            part(
                x,
                y - d / 2 - 0.012,
                0.08 + j * step,
                w - 0.045,
                0.03,
                step - 0.017,
                accent,
            )
            part(
                x, y - d / 2 - 0.045, 0.08 + (j + 0.5) * step, 0.22, 0.045, 0.035, gold
            )
        for s in (-1, 1):
            part(x + s * (w / 2 - 0.08), y, 0, 0.08, d - 0.06, 0.06, BLACK)

    def fan(x, y):
        oval(x, y, 0, 0.48, 0.44, 0.09, BLACK)
        part(x, y, 0.05, 0.068, 0.07, 1.17, METAL)
        # Four blades and a perforated guard in the vertical XZ plane.
        for j in range(32):
            a = 2 * np.pi * j / 32
            oval(
                x + 0.31 * np.cos(a),
                y,
                1.17 + 0.31 * np.sin(a),
                0.074,
                0.084,
                0.074,
                BLACK,
            )
            if j % 8 == 0:
                oval(
                    x + 0.15 * np.cos(a),
                    y,
                    1.21 + 0.15 * np.sin(a) - (0.15 if j % 16 else 0.06),
                    0.3 if j % 16 == 0 else 0.125,
                    0.08,
                    0.125 if j % 16 == 0 else 0.3,
                    accent,
                )
        oval(x, y - 0.055, 1.125, 0.17, 0.13, 0.17, WHITE)

    def teddy(x, y, z, c, bunny=False):
        # Paired ears, contrasting muzzle, paws and a red bow.
        oval(x, y, z + 0.045, 0.41, 0.33, 0.43, c)
        oval(x, y - 0.11, z + 0.102, 0.26, 0.16, 0.28, WHITE)
        oval(x, y, z + 0.39, 0.47, 0.4, 0.42, c)
        for s in (-1, 1):
            ex = x + s * 0.165
            oval(ex, y, z + 0.69, 0.15, 0.13, 0.32 if bunny else 0.16, c)
            oval(ex, y - 0.046, z + 0.725, 0.087, 0.072, 0.23 if bunny else 0.087, pink)
            oval(x + s * 0.087, y - 0.185, z + 0.607, 0.046, 0.04, 0.051, BLACK)
            oval(x + s * 0.202, y - 0.042, z + 0.188, 0.145, 0.18, 0.235, c)
            oval(x + s * 0.137, y - 0.13, z, 0.176, 0.225, 0.175, c)
            oval(x + s * 0.063, y - 0.165, z + 0.364, 0.13, 0.07, 0.092, red)
        oval(x, y - 0.181, z + 0.46, 0.22, 0.123, 0.145, WHITE)
        oval(x, y - 0.237, z + 0.535, 0.072, 0.047, 0.051, BLACK)

    def picture(y, z, c):
        part(0.066, y, z, 0.075, 0.74, 0.89, wood)
        part(0.11, y, z + 0.04, 0.025, 0.65, 0.81, WHITE)
        oval(0.128, y + 0.09, z + 0.43, 0.035, 0.28, 0.28, gold)
        oval(0.139, y - 0.075, z + 0.1, 0.04, 0.48, 0.37, c)

    def chair(x, y, reverse=False):
        start = len(chunks)
        part(x, y, 0, 0.49, 0.49, 0.85, wood, "chair_04")
        if reverse:
            for a in chunks[start:]:
                a[:, :2] = 2 * np.array([x, y]) - a[:, :2]
                a[:, 6:8] *= -1

    def bedroom():
        x = [1.62, W - 1.56, 1.42][i]
        bw = [1.58, 1.88, 1.25][i]
        side = W - 0.87 if i != 1 else 0.9
        rug(x, D - 2.21, bw + 1.15, 1.68)
        part(x, D - 0.105, 0.06, bw + 0.14, 0.16, 1.13, wood, radius=0.06)
        part(x, D - 1.21, 0, bw, 2, 0.32, wood)
        part(x, D - 1.21, 0.32, bw, 2, 0.25, WHITE, radius=0.11)
        part(x, D - 1.48, 0.545, bw + 0.08, 1.53, 0.165, accent, radius=0.079)
        for dy in (0.0, 0.1, 0.2):
            part(
                x,
                D - 2.06 + dy,
                0.708,
                bw - 0.07,
                0.066,
                0.012,
                gold if dy == 0.1 else WHITE,
            )
        for s in (-1, 1):
            oval(x + s * bw * 0.238, D - 0.48, 0.55, bw * 0.47, 0.46, 0.23, WHITE)
            tx = x + s * (bw / 2 + 0.33)
            drawers(tx, D - 0.4, 0.51, 0.54, 0.56, 2)
            if s == 1:
                part(tx, D - 0.4, 0.56, 0.4, 0.4, 0.52, WHITE, "lamp_01")
            else:
                books(tx - 0.16, D - 0.4, 0.56, 4)
        teddy(
            x - 0.21,
            D - 1.01,
            0.705,
            (207, 134, 79) if i != 1 else (244, 195, 145),
            i == 2,
        )
        if i == 1:
            teddy(x + 0.4, D - 1.24, 0.705, pink, True)
        table(side, D - 0.48, 1.48, 0.76, 0.77)
        part(side, D - 0.35, 0.77, 0.08, 0.12, 0.17, BLACK)
        part(side, D - 0.35, 0.9, 0.69, 0.07, 0.42, BLACK)
        part(side, D - 0.395, 0.93, 0.62, 0.014, 0.35, sky)
        part(side, D - 0.67, 0.77, 0.51, 0.18, 0.028, METAL)
        books(side - 0.64, D - 0.42, 0.77, 3)
        plant(side + 0.51, D - 0.44, 0.77, 0.5)
        chair(side, D - 1.18, True)
        fan(side, D - 1.99)
        # Keep the doors on the aisle side, clear of the wall baseboard.
        wy = 1.12
        part(0.415, wy, 0, 0.66, 1.79, 1.66, wood)
        for sign in (-1, 1):
            part(
                0.765,
                wy + 0.442 * sign,
                0.065,
                0.045,
                0.86,
                1.54,
                WHITE if i == 1 else accent,
            )
            part(0.81, wy + 0.09 * sign, 0.78, 0.058, 0.04, 0.35, gold)
        if i == 0:
            part(W - 0.51, 0.91, 0, 0.55, 1.4, 1.02, BLACK, "bike_01")
        elif i == 1:
            part(W - 0.7, 0.69, 0, 1.05, 1, 0.64, accent, "beanbag")
        else:
            drawers(W - 0.81, 0.54, 1.13, 0.58, 0.62, 2)
            teddy(W - 0.81, 0.54, 0.62, pink)
        part(W / 2, 0.53, 0, 0.4, 0.28, 0.48, red, "handbag")
        picture(D - 1.1, 1.23, accent)
        picture(D - 2.05, 1.14, red)

    def living():
        x = [2.51, W - 2.61, W * 0.49][i]
        y = D - 1.05
        rug(x, y - 1.19, 3.04, 2.18)
        if i != 1:
            part(x, y, 0, 2.47, 1.04, 0.94, accent, "sofa")
        else:
            part(x, y, 0, 2.54, 1, 0.33, wood)
            part(x, y + 0.4, 0.31, 2.54, 0.2, 0.65, accent, radius=0.09)
            for j in (-1, 0, 1):
                part(x + 0.775 * j, y - 0.1, 0.32, 0.76, 0.8, 0.21, accent, radius=0.09)
            for s in (-1, 1):
                part(x + 1.23 * s, y, 0.29, 0.15, 1, 0.43, accent, radius=0.06)
            # Chaise extension along the open end, clear of the coffee table.
            part(x + 0.99, y - 0.97, 0.025, 0.59, 0.95, 0.29, wood)
            part(x + 0.99, y - 0.97, 0.315, 0.59, 0.95, 0.21, accent, radius=0.09)
        for s in (-1, 1):
            part(
                x + s * 0.76,
                y + 0.025,
                0.48,
                0.42,
                0.22,
                0.43,
                gold if s == 1 else red,
                radius=0.105,
            )
        coffee = x - 0.45 if i == 1 else x
        table(coffee, y - 1.26, 1.33, 0.69, 0.43)
        fruit(coffee + 0.29, y - 1.26, 0.43)
        for j in range(3):
            part(
                coffee - 0.37, y - 1.25, 0.43 + j * 0.042, 0.31, 0.39, 0.042, palette[j]
            )
        part(coffee - 0.12, y - 1.45, 0.43, 0.08, 0.19, 0.038, BLACK)
        tx = x
        part(tx, 0.43, 0, 2.47, 0.56, 0.48, wood)
        for j in (-1, 0, 1):
            part(tx + j * 0.8, 0.728, 0.07, 0.77, 0.04, 0.34, accent)
            part(tx + j * 0.8, 0.76, 0.24, 0.21, 0.045, 0.032, METAL)
        part(tx, 0.43, 0.48, 0.53, 0.25, 0.09, BLACK)
        part(tx, 0.43, 0.57, 1.61, 0.08, 0.92, BLACK)
        part(tx, 0.478, 0.61, 1.52, 0.025, 0.83, (65, 89, 123))
        plant(tx - 0.99, 0.42, 0.48, 0.58)
        books(tx + 0.87, 0.43, 0.48, 4)
        side = W - 0.72 if i != 1 else 0.76
        plant(side, D - 0.57, 0, 1.72)
        part(side, y - 1.17, 0, 0.91, 0.89, 0.9, accent, "chair_01")
        if i == 0:
            table(side, 1.14, 1.14, 0.76, 0.76)
            chair(side, 0.52, True)
            fruit(side, 1.14, 0.76)
        elif i == 1:
            part(side, 0.78, 0, 1.03, 1, 0.68, accent, "beanbag")
            fan(W - 0.36, 1.16)
        else:
            drawers(side, 0.71, 1.13, 0.6, 0.83, 3)
            part(side, 0.71, 0.83, 0.46, 0.43, 0.55, WHITE, "lamp_01")
            part(0.65, 1.24, 0, 0.54, 1.64, 1.09, BLACK, "bike_01")
        for j in range(3):
            picture(D - 1.03 - j * 0.89, 1.18, palette[j])
        # Open bookcase opposite the reading chair.
        bx = 0.48 if i != 1 else W - 0.49
        if i != 2:
            part(bx, D - 0.045, 0.08, 0.77, 0.038, 1.68, wood)
            part(bx, D - 0.29, 1.76, 0.78, 0.47, 0.055, wood)
        for j in range(4):
            part(bx, D - 0.29, 0.1 + j * 0.41, 0.77, 0.47, 0.055, wood)
            books(bx - 0.29, D - 0.29, 0.155 + j * 0.41, 5 + j % 3)
        for s in (-1, 1):
            part(bx + s * 0.36, D - 0.29, 0, 0.059, 0.47, 1.76, wood)

    def kitchen():
        fridge = 0.56 if i != 1 else W - 0.56
        left = 1.06 if i != 1 else 0.13
        right = W - 0.13 if i != 1 else W - 1.06
        x = (left + right) / 2
        w = right - left
        part(fridge, D - 0.47, 0, 0.85, 0.84, 1.68, METAL, radius=0.065)
        part(fridge, D - 0.9, 1.28, 0.82, 0.04, 0.038, BLACK)
        for z in (0.71, 1.38):
            part(fridge - 0.3, D - 0.936, z, 0.055, 0.07, 0.31, BLACK)
        for j in range(3):
            part(
                fridge + 0.06 + j * 0.096,
                D - 0.9,
                1.45 + 0.075 * (j % 2),
                0.081,
                0.028,
                0.091,
                palette[j],
            )
        part(x, D - 0.415, 0.035, w, 0.74, 0.83, wood)
        part(x, D - 0.415, 0.865, w + 0.04, 0.79, 0.065, BLACK)
        step = w / 7
        for j in range(7):
            cx = left + (j + 0.5) * step
            part(cx, D - 0.8, 0.096, step - 0.021, 0.045, 0.72, accent)
            part(cx, D - 0.838, 0.717, 0.22, 0.045, 0.032, METAL)
        stove = left + 0.51 if i != 2 else right - 0.51
        sink = x
        part(stove, D - 0.856, 0.153, 0.75, 0.066, 0.55, BLACK)
        part(stove, D - 0.899, 0.213, 0.64, 0.03, 0.33, (88, 96, 104))
        part(stove, D - 0.928, 0.608, 0.61, 0.06, 0.039, METAL)
        part(stove, D - 0.436, 0.93, 0.82, 0.675, 0.025, METAL)
        for a in (-1, 1):
            for b in (-1, 1):
                oval(
                    stove + 0.19 * a,
                    D - 0.436 + 0.16 * b,
                    0.95,
                    0.265,
                    0.265,
                    0.05,
                    BLACK,
                )
        part(stove - 0.18, D - 0.44, 0.99, 0.26, 0.5, 0.17, METAL, "pan_01")
        part(sink, D - 0.43, 0.93, 0.78, 0.52, 0.025, METAL)
        part(sink, D - 0.43, 0.956, 0.61, 0.38, 0.01, (94, 127, 143))
        part(sink, D - 0.124, 0.93, 0.045, 0.045, 0.33, METAL)
        part(sink, D - 0.254, 1.22, 0.055, 0.3, 0.05, METAL)
        other = right - 0.49 if i != 2 else left + 0.49
        part(other, D - 0.42, 0.93, 0.28, 0.45, 0.45, WHITE, "small_appliance_01")
        part(other + 0.26, D - 0.43, 0.93, 0.135, 0.21, 0.37, wood, "knifeblock")
        for loc in (stove, other):
            for s in (-1, 1):
                part(loc + s * 0.233, D - 0.209, 1.56, 0.45, 0.39, 0.63, wood)
                part(loc + s * 0.233, D - 0.418, 1.58, 0.44, 0.025, 0.59, WHITE)
                part(loc + s * 0.079, D - 0.45, 1.65, 0.04, 0.037, 0.176, BLACK)
        plant(x - 0.65, D - 0.41, 0.93, 0.5)
        for j in range(3):
            cx = x + 0.51 + 0.166 * j
            part(
                cx,
                D - 0.46,
                0.93,
                0.144,
                0.144,
                0.2 + j * 0.032,
                palette[j],
                radius=0.052,
            )
            part(cx, D - 0.46, 1.13 + j * 0.032, 0.145, 0.145, 0.04, wood)
        tx = [W * 0.58, W * 0.45, W * 0.62][i]
        ty = [1.37, 1.61, 1.34][i]
        rug(tx, ty, 2.44, 1.95)
        if i == 1:
            drawers(tx, ty, 1.93, 0.93, 0.9, 3)
        else:
            table(tx, ty, 1.95, 0.93, 0.79)
        top = 0.9 if i == 1 else 0.79
        fruit(tx, ty, top)
        for s in (-1, 1):
            oval(tx + s * 0.63, ty, top, 0.36, 0.36, 0.045, WHITE)
            oval(tx + s * 0.63, ty, top + 0.04, 0.23, 0.23, 0.065, gold)
            part(tx + s * 0.42, ty + 0.247, top, 0.13, 0.13, 0.17, accent, radius=0.055)
            if i == 1:
                part(tx + s * 0.56, ty - 0.72, 0, 0.46, 0.46, 0.6, wood, "stool_02")
            else:
                for side in (-1, 1):
                    chair(tx + s * 0.59, ty + side * 0.73, side < 0)
        if i == 2:
            part(0.54, 1.04, 0, 0.84, 0.84, 0.98, WHITE)
            oval(0.54, 0.606, 0.2, 0.59, 0.1, 0.59, BLACK)
            oval(0.54, 0.555, 0.27, 0.45, 0.1, 0.45, METAL)
            part(0.54, 1.04, 0.98, 0.49, 0.48, 0.48, wood, "basket")
        else:
            plant(0.56 if i == 0 else W - 0.56, 0.75, 0, 1.43)
        # Coffee station along the return wall with a terracotta water filter.
        cy = D - 1.82 if i == 0 else (1.18 if i == 1 else 2.28)
        table(0.43, cy, 0.66, 1.36, 0.83)
        oval(0.43, cy + 0.27, 0.83, 0.41, 0.41, 0.61, (187, 94, 52))
        part(0.43, cy + 0.27, 1.135, 0.412, 0.412, 0.038, wood, radius=0.018)
        oval(0.43, cy + 0.27, 1.412, 0.31, 0.31, 0.076, wood)
        part(0.66, cy + 0.27, 1.005, 0.13, 0.055, 0.048, METAL)
        for j in range(3):
            part(
                0.43,
                cy - 0.53 + j * 0.165,
                0.83,
                0.127,
                0.127,
                0.17,
                palette[j],
                radius=0.052,
            )
        picture(cy, 1.55, green)

    def bathroom():
        # A tiled wet area with a low sill, aluminium tracks and glass.
        split = W - [1.16, 1.36, 1.22][i]
        sx = (W + split) / 2
        part(sx, D - 0.8, 0.003, W - split, 1.59, 0.04, (107, 155, 166), "tile")
        for z in (0.044, 1.90):
            part(split, D - 0.8, z, 0.045, 1.59, 0.045, METAL)
            part(sx, D - 1.59, z, W - split, 0.045, 0.045, METAL)
        for yy in (D - 0.04, D - 1.59):
            part(split, yy, 0, 0.04, 0.04, 1.94, METAL)
        part(split, D - 0.8, 0.09, 0.015, 1.55, 1.81, sky, "glass")
        part(sx + 0.42, D - 1.59, 0.09, W - split - 0.84, 0.015, 1.81, sky, "glass")
        part(sx, D - 0.28, 2.14, 0.065, 0.56, 0.06, METAL)
        oval(sx, D - 0.52, 1.99, 0.37, 0.37, 0.21, WHITE)
        part(sx, D - 0.062, 1.1, 0.038, 0.04, 1.05, WHITE)
        oval(sx, D - 0.094, 1.05, 0.15, 0.12, 0.15, METAL)
        part(sx, D - 1.24, 0.044, 0.19, 0.19, 0.015, BLACK)
        part(W - 0.245, D - 0.19, 1.27, 0.42, 0.32, 0.045, wood)
        for j in range(3):
            bottle(W - 0.386 + j * 0.127, D - 0.19, 1.315, j)
        cx = 1 if i != 1 else 1.16
        vanity = len(chunks)
        drawers(cx, D - 0.41, 1.57, 0.69, 0.83, 3)
        part(cx, D - 0.41, 0.83, 1.64, 0.74, 0.07, BLACK)
        oval(cx, D - 0.45, 0.89, 0.72, 0.48, 0.186, WHITE)
        oval(cx, D - 0.45, 1.036, 0.52, 0.32, 0.044, (174, 206, 209))
        part(cx, D - 0.154, 0.9, 0.054, 0.055, 0.37, METAL)
        part(cx, D - 0.25, 1.23, 0.055, 0.24, 0.044, METAL)
        plant(cx - 0.596, D - 0.437, 0.9, 0.57)
        for j in range(2):
            bottle(cx + 0.452 + j * 0.16, D - 0.39, 0.9, j)
        part(cx, D - 0.068, 1.25, 1.35, 0.1, 0.98, wood)
        part(cx, D - 0.132, 1.31, 1.22, 0.04, 0.86, (183, 216, 224))
        rug(cx, D - 1.28, 1.52, 0.73)
        if i == 2:
            # Place the entire vanity against the side wall, including its faucets.
            for points in chunks[vanity:]:
                points[:, 0], points[:, 1] = D - points[:, 1], D - 2.13 + points[:, 0]
                points[:, 6], points[:, 7] = -points[:, 7], points[:, 6].copy()
        wc = wx
        part(wc, D - 0.21, 0, 0.47, 0.34, 0.86, WHITE, radius=0.075)
        oval(wc, D - 0.21, 0.854, 0.098, 0.098, 0.029, METAL)
        oval(wc, D - 0.55, 0, 0.353, 0.53, 0.355, WHITE)
        oval(wc, D - 0.618, 0.22, 0.48, 0.656, 0.23, WHITE)
        oval(wc, D - 0.618, 0.436, 0.5, 0.655, 0.071, WHITE)
        oval(wc, D - 0.618, 0.49, 0.31, 0.44, 0.025, (115, 152, 168))
        rug(sx, D - 1.99, W - split, 0.62)
        for j in range(2):
            if i == 2:
                xx = 1.12 + 0.49 * j
                part(xx, D - 0.13, 1.41, 0.47, 0.09, 0.05, METAL)
                part(xx, D - 0.18, 0.72, 0.405, 0.073, 0.71, palette[j])
                part(xx, D - 0.22, 0.79, 0.4, 0.02, 0.056, WHITE)
                continue
            yy = D - 1.36 - 0.49 * j
            part(0.149, yy, 1.41, 0.09, 0.47, 0.05, METAL)
            part(0.18, yy, 0.72, 0.073, 0.405, 0.71, palette[j])
            part(0.22, yy, 0.79, 0.02, 0.4, 0.056, WHITE)
        base = 0
        if i == 1:
            # Compact laundry corner with a front loader facing the aisle.
            part(0.53, 0.55, 0, 0.81, 0.8, 0.92, WHITE, radius=0.048)
            oval(0.95, 0.55, 0.16, 0.095, 0.58, 0.58, BLACK)
            oval(0.995, 0.55, 0.23, 0.06, 0.44, 0.44, METAL)
            part(0.947, 0.55, 0.78, 0.033, 0.59, 0.073, accent)
            base = 0.92
        part(0.53, 0.55, base, 0.64, 0.62, 0.68, wood, "basket")
        for j in range(3):
            oval(0.53, 0.41 + j * 0.14, base + 0.54, 0.49, 0.213, 0.204, palette[j])
        if i == 0:
            plant(1.66, 0.54, 0, 1.43)
        elif i == 1:
            table(2.16, 0.54, 1.05, 0.67, 0.57)
            for j in range(3):
                part(
                    2.02,
                    0.54,
                    0.57 + j * 0.104,
                    0.51,
                    0.43,
                    0.1,
                    palette[j],
                    radius=0.045,
                )
            plant(2.44, 0.54, 0.57, 0.6)
        else:
            part(1.56, 0.51, 0, 0.48, 0.48, 0.51, wood, "stool_02")
            plant(1.56, 0.51, 0.51, 0.74)

    def bottle(x, y, z, j):
        h = 0.18 + j * 0.05
        part(x, y, z, 0.105, 0.105, h, palette[j], radius=0.043)
        part(x, y, z + h, 0.056, 0.056, 0.052, WHITE)

    WHITE_TILE = (217, 227, 216)
    gold, red, green, pink, sky = (
        (248, 185, 53),
        (223, 82, 57),
        (79, 151, 83),
        (252, 163, 176),
        (151, 213, 245),
    )
    for k, room in enumerate(("sala", "quarto", "banheiro", "cozinha")):
        for i, (W, D) in enumerate(
            (
                [(5.64, 4.65), (5.69, 4.41), (5.78, 4.82)],
                [(5.1, 4.96), (5.35, 5.04), (4.96, 4.9)],
                [(5.65, 3.65), (5.83, 3.85), (5.10, 3.73)],
                [(5.21, 4.16), (5.56, 4.38), (5.42, 3.92)],
            )[k]
        ):
            if selected and f"{room}_{i + 1:02}" not in selected:
                continue
            rng = np.random.default_rng(410 + k * 3 + i)
            chunks = []
            wood = ((191, 133, 86), (152, 99, 62), (208, 163, 109))[i]
            accent = ((46, 151, 155), (196, 94, 70), (71, 112, 181))[i]
            palette = (accent, gold, red, green, pink, WHITE)
            wx = (
                [2.51, W - 2.61, W * 0.49],
                [1.62, W - 1.56, 1.42],
                [2.54, 2.69, 2.14],
                [(W + 0.93) / 2, (W - 0.93) / 2, (W + 0.93) / 2],
            )[k][i]
            sill = [1.06, 1.21, 1.54, 1.06][k]
            half, pane = (0.37, 0.78) if k == 2 else (0.82, 1.18)
            wall = None
            part(
                W / 2,
                D / 2,
                -0.04,
                W,
                D,
                0.04,
                [(228, 209, 178), (234, 226, 213), (211, 205, 190)][i],
            )
            wall = (
                [(250, 228, 195), (216, 233, 217), (223, 221, 239)][i]
                if k < 2
                else WHITE_TILE
            )
            part(0.02, D / 2, 0, 0.04, D, 2.88, wall)
            for lo, hi, z, h in (
                (0.04, wx - half, 0, 2.88),
                (wx + half, W, 0, 2.88),
                (wx - half, wx + half, 0, sill),
                (wx - half, wx + half, sill + pane, 2.88 - pane - sill),
            ):
                part((lo + hi) / 2, D + 0.02, z, hi - lo, 0.04, h, wall)
            part(0.06, D / 2, 0, 0.043, D, 0.105, wood)
            part(W / 2, D - 0.021, 0, W, 0.043, 0.105, wood)
            window(wx, sill)
            (living, bedroom, bathroom, kitchen)[k]()
            samples = np.vstack(chunks)
            chunks.clear()
            data = scan(samples, W, D, rng)
            if i == 1:
                data[:, 0] = W - data[:, 0]
            elif i == 2:
                data[:, :2] = data[:, [1, 0]]
            print(room, i + 1, len(data), flush=True)
            np.save(folder / f"{room}_{i + 1:02}.npy", data.astype("f4"))
            del samples, data


if __name__ == "__main__":
    if "bpy" in sys.modules:
        args = sys.argv[sys.argv.index("--") + 1 :]
        generate(Path(args[0]), set(args[1:]))
    else:
        import pyvista as pv

        CACHE.mkdir(parents=True, exist_ok=True)
        OUT.mkdir(parents=True, exist_ok=True)
        for name in ASSETS:
            path = CACHE / f"{name}.glb"
            if not path.exists():
                urlretrieve(URL + name + ".glb", path)
        with TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    "blender",
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-P",
                    __file__,
                    "--",
                    tmp,
                    *sys.argv[1:],
                ],
                check=True,
            )
            files = sorted(Path(tmp).glob("*.npy"))
            assert (
                {f.stem for f in files} == set(sys.argv[1:])
                if sys.argv[1:]
                else len(files) == 12
            )
            for f in files:
                data = np.load(f)
                cloud = pv.PolyData(data[:, :3])
                cloud["RGB"] = data[:, 3:].clip(0, 255).astype("u1")
                dest = OUT / f.with_suffix(".ply").name
                cloud.save(dest, texture="RGB")
                check = pv.read(dest)
                assert np.array_equal(check.points, cloud.points) and np.array_equal(
                    check["RGB"], cloud["RGB"]
                )
                assert (
                    np.isfinite(check.points).all()
                    and np.ptp(check.points, axis=0).max() <= 6
                )
                print(
                    dest.name,
                    check.n_points,
                    np.ptp(check.points, axis=0),
                    round(check["RGB"].mean()),
                )
