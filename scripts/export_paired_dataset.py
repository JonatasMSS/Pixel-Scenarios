#!/usr/bin/env python3
"""Organiza dataset/final no formato plano pareado:

  <output_dir>/
    inputs/
      001.png
      002.png
      ...
    targets/
      001.png
      002.png
      ...
    mapping.csv   (opcional: mapeia 001.png -> cena, grupo e ângulo original)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import zipfile
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
FINAL_DIR = REPO_ROOT / "dataset" / "final"
DEFAULT_OUT_DIR = REPO_ROOT / "dataset" / "paired"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_image(src: Path, dst: Path, white_bg: bool, resize_to: int | None, resampling: Image.Resampling) -> tuple[int, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not white_bg and resize_to is None:
        shutil.copy2(src, dst)
        with Image.open(dst) as im:
            return im.size

    with Image.open(src) as im:
        if white_bg and (im.mode in ("RGBA", "LA") or "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            im = im.convert("RGB") if white_bg else im.copy()
        if resize_to is not None and im.size != (resize_to, resize_to):
            im = im.resize((resize_to, resize_to), resample=resampling)
        im.save(dst, format="PNG")
        return im.size


def main() -> None:
    ap = argparse.ArgumentParser(description="Exporta dataset/final no formato inputs/001.png + targets/001.png.")
    ap.add_argument("--final-dir", type=Path, default=FINAL_DIR)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--include-360-mirrors", action="store_true", help="Inclui os 24 espelhos idênticos de Angulo 360 (216 em vez de 192).")
    ap.add_argument("--white-bg-inputs", action="store_true", help="Compõe inputs RGBA transparentes sobre fundo branco RGB.")
    ap.add_argument("--resize-inputs", type=int, default=None, help="Opcional: redimensiona inputs para NxN (ex.: 512).")
    ap.add_argument("--zip", dest="make_zip", action="store_true", help="Gera também <output_dir>.zip.")
    args = ap.parse_args()

    csv_path = args.final_dir / "dataset.csv"
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not args.include_360_mirrors:
        rows = [r for r in rows if str(r.get("is_360_mirror_of_0", "")).lower() != "true"]

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    inputs_dir = args.output_dir / "inputs"
    targets_dir = args.output_dir / "targets"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)

    mapping_rows = []
    for idx, row in enumerate(rows, start=1):
        fname = f"{idx:03d}.png"
        src_in = args.final_dir / row["input_path"]
        src_tgt = args.final_dir / row["output_path"]
        dst_in = inputs_dir / fname
        dst_tgt = targets_dir / fname

        in_size = copy_image(src_in, dst_in, args.white_bg_inputs, args.resize_inputs, Image.Resampling.LANCZOS)
        tgt_size = copy_image(src_tgt, dst_tgt, False, None, Image.Resampling.NEAREST)

        if not args.white_bg_inputs and args.resize_inputs is None:
            assert sha256_file(src_in) == sha256_file(dst_in)
        assert sha256_file(src_tgt) == sha256_file(dst_tgt)

        mapping_rows.append({
            "filename": fname,
            "original_id": row["id"],
            "dataset_group": row["dataset_group"],
            "subgroup": row["subgroup"],
            "scene": row["scene"],
            "angle": row["angle"],
            "input_path": f"inputs/{fname}",
            "target_path": f"targets/{fname}",
            "input_size": f"{in_size[0]}x{in_size[1]}",
            "target_size": f"{tgt_size[0]}x{tgt_size[1]}",
        })

    # Validação final 1-para-1
    in_names = sorted(p.name for p in inputs_dir.glob("*.png"))
    tgt_names = sorted(p.name for p in targets_dir.glob("*.png"))
    assert in_names == tgt_names and len(in_names) == len(rows)

    map_csv = args.output_dir / "mapping.csv"
    with open(map_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mapping_rows[0].keys()))
        w.writeheader()
        w.writerows(mapping_rows)

    print(
        f"OK: {len(in_names)} pares criados em {args.output_dir} "
        f"(inputs/{in_names[0]}..{in_names[-1]} <-> targets/{tgt_names[0]}..{tgt_names[-1]})"
    )

    if args.make_zip:
        zip_path = args.output_dir.with_suffix(".zip")
        tmp_zip = zip_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(args.output_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, Path("dataset") / p.relative_to(args.output_dir))
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            bad = zf.testzip()
            assert bad is None, f"ZIP corrompido em {bad}"
        os.replace(tmp_zip, zip_path)
        print(f"ZIP criado e verificado: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")


if __name__ == "__main__":
    main()
