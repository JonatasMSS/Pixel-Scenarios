#!/usr/bin/env python3
"""Redimensiona as imagens pixel art (1024x1024 -> 512x512) usando interpolação.

Por padrão usa interpolação `nearest` (vizinho mais próximo) para preservar os pixels
quadrados nítidos sem borrar bordas da pixel art, mas aceita outros modos via `--method`.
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
DEFAULT_INPUT_DIR = REPO_ROOT / "dataset" / "processed"
FINAL_DIR = REPO_ROOT / "dataset" / "final"
FINAL_OUTPUTS_DIR = FINAL_DIR / "outputs"
FINAL_CSV = FINAL_DIR / "dataset.csv"
FINAL_ZIP = REPO_ROOT / "dataset" / "final.zip"

RESAMPLING_MAP: dict[str, Image.Resampling] = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
    "box": Image.Resampling.BOX,
    "hamming": Image.Resampling.HAMMING,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resize_png(src: Path, dst: Path, size: int, resampling: Image.Resampling) -> tuple[tuple[int, int], tuple[int, int]]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        orig_size = im.size
        resized = im.resize((size, size), resample=resampling) if orig_size != (size, size) else im.copy()
    tmp_dst = dst.with_suffix(".png.tmp")
    resized.save(tmp_dst, format="PNG")
    os.replace(tmp_dst, dst)
    return orig_size, (size, size)


def resize_directory(input_dir: Path, output_dir: Path, size: int, method: str) -> int:
    resampling = RESAMPLING_MAP[method]
    pngs = sorted(input_dir.rglob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"Nenhum PNG encontrado em {input_dir}")

    for src in pngs:
        rel = src.relative_to(input_dir)
        dst = output_dir / rel
        resize_png(src, dst, size, resampling)

    # Verificação final de todas as dimensões
    bad = []
    for src in pngs:
        dst = output_dir / src.relative_to(input_dir)
        with Image.open(dst) as im:
            if im.size != (size, size):
                bad.append((str(dst), im.size))
    if bad:
        raise RuntimeError(f"Imagens fora do tamanho {size}x{size}: {bad[:5]}")
    return len(pngs)


def sync_final_dataset(processed_dir: Path, size: int) -> None:
    if not FINAL_DIR.exists() or not FINAL_CSV.exists():
        print("Pasta dataset/final não encontrada; pulando sincronização.")
        return

    # Copia os PNGs 512x512 de processed/ -> final/outputs/
    count = 0
    for src in sorted(processed_dir.rglob("*.png")):
        rel = src.relative_to(processed_dir)
        dst = FINAL_OUTPUTS_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        assert sha256_file(src) == sha256_file(dst), f"Hash divergiu em {rel}"
        count += 1

    # Atualiza width/height das saídas em final/dataset.csv
    with open(FINAL_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    for row in rows:
        out_p = FINAL_DIR / row["output_path"]
        with Image.open(out_p) as im:
            assert im.size == (size, size), f"Saída inesperada em {out_p}: {im.size}"
        row["width"] = str(size)
        row["height"] = str(size)

    tmp_csv = FINAL_CSV.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_csv, FINAL_CSV)

    # Regera dataset/final.zip atomicamente e testa integridade
    tmp_zip = FINAL_ZIP.with_suffix(".zip.tmp")
    zipped = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(FINAL_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, Path("final") / p.relative_to(FINAL_DIR))
                zipped += 1
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"ZIP corrompido no arquivo: {bad_member}")
    os.replace(tmp_zip, FINAL_ZIP)
    size_mb = FINAL_ZIP.stat().st_size / (1024 * 1024)
    print(
        f"Sincronizado dataset/final/: {count} outputs ({size}x{size}), "
        f"dataset.csv atualizado ({len(rows)} linhas) e final.zip recriado ({size_mb:.2f} MB, {zipped} arquivos)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Redimensiona imagens pixel art para 512x512 usando interpolação."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Pasta de entrada com PNGs.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Pasta de saída (padrão: sobrescreve in-place).")
    parser.add_argument("--size", type=int, default=512, help="Tamanho alvo quadrado (padrão: 512).")
    parser.add_argument(
        "--method",
        choices=sorted(RESAMPLING_MAP.keys()),
        default="nearest",
        help="Método de interpolação (padrão: nearest para manter pixels nítidos).",
    )
    parser.add_argument(
        "--sync-final",
        action="store_true",
        help="Atualiza também dataset/final/outputs/, dataset/final/dataset.csv e dataset/final.zip.",
    )
    args = parser.parse_args()

    out_dir = args.output_dir or args.input_dir
    n = resize_directory(args.input_dir, out_dir, args.size, args.method)
    print(f"Redimensionadas {n} imagens em {out_dir} para {args.size}x{args.size} (interpolação: {args.method}).")

    if args.sync_final:
        sync_final_dataset(out_dir, args.size)


if __name__ == "__main__":
    main()
