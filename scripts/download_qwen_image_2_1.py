#!/usr/bin/env python3
"""Baixa o modelo completo Qwen/Qwen-Image-2.1 diretamente para o cache em `src/models/cache`.

A pasta `src/models/weights/` permanece exclusiva para pesos finetunados (LoRA)
fornecidos opcionalmente via flag ao executar o pipeline.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "src" / "models"
DEFAULT_REPO_ID = "Qwen/Qwen-Image-2.1"
DEFAULT_CACHE_DIR = MODELS_DIR / "cache"


def format_bytes(num_bytes: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baixa o modelo base completo Qwen/Qwen-Image-2.1 para src/models/cache.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help="ID do repositório no Hugging Face Hub.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Branch, tag ou hash de commit específico no Hugging Face Hub.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Pasta de cache do Hugging Face Hub onde o modelo será armazenado.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Token do Hugging Face (opcional; também lê HF_TOKEN do ambiente).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Número de downloads paralelos.",
    )
    parser.add_argument(
        "--allow-patterns",
        nargs="+",
        default=None,
        help="Padrões glob para baixar apenas subconjuntos de arquivos.",
    )
    parser.add_argument(
        "--ignore-patterns",
        nargs="+",
        default=None,
        help="Padrões glob de arquivos a ignorar no download.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Força o re-download mesmo que os arquivos já existam em cache.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simula o download mostrando os arquivos e o tamanho total sem baixar.",
    )
    return parser.parse_args(argv)


def download_model(args: argparse.Namespace) -> None:
    token = args.token or os.environ.get("HF_TOKEN") or None

    if not args.dry_run:
        args.cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Repositório : {args.repo_id}")
    print(f"Cache dir   : {args.cache_dir}")
    if args.revision:
        print(f"Revision    : {args.revision}")

    if args.dry_run:
        print("\nExecutando em modo --dry-run (nenhum arquivo será baixado)...")
        info = HfApi(token=token).model_info(
            repo_id=args.repo_id,
            revision=args.revision,
            files_metadata=True,
        )
        siblings = list(info.siblings or [])

        if args.allow_patterns:
            siblings = [
                s for s in siblings
                if any(fnmatch.fnmatch(s.rfilename, pat) for pat in args.allow_patterns)
            ]
        if args.ignore_patterns:
            siblings = [
                s for s in siblings
                if not any(fnmatch.fnmatch(s.rfilename, pat) for pat in args.ignore_patterns)
            ]

        total_bytes = sum(s.size or 0 for s in siblings)
        print(f"Arquivos no snapshot: {len(siblings)} ({format_bytes(total_bytes)})")
        for s in siblings:
            print(f"  {format_bytes(s.size or 0):>10}  {s.rfilename}")
        return

    print("\nIniciando download do modelo base para o cache...")
    snapshot_path = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        cache_dir=args.cache_dir,
        token=token,
        allow_patterns=args.allow_patterns,
        ignore_patterns=args.ignore_patterns,
        force_download=args.force_download,
        max_workers=max(1, args.max_workers),
    )
    print(f"\nDownload concluído no cache: {snapshot_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        download_model(args)
    except KeyboardInterrupt:
        print("\nDownload interrompido pelo usuário.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
