"""Etapa 4: Edição estilizada em pixel art via Qwen Image (GPU CUDA por padrão; use `--mock` sem GPU)."""

from __future__ import annotations

import gc
import logging

from PIL import Image

from context.config import DEFAULT_EDIT_PROMPT, PipelineConfig
from context.pipeline_context import PipelineContext
from pipeline.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class QwenImageEditHandler(BaseHandler):
    """Recebe as vistas isométricas de `context.output_images` e gera a versão pixel art.

    Opera em modo `local_gpu` por padrão com trava explícita exigindo CUDA antes
    de qualquer carregamento. Use `--mock` (`qwen_mode="mock"`) para testes sem GPU.
    """

    def run(self, context: PipelineContext) -> PipelineContext:
        if not context.output_images:
            raise ValueError(
                "QwenImageEditHandler requer `context.output_images` preenchido pela etapa anterior."
            )

        if context.configs is None:
            context.configs = PipelineConfig()
        cfg = context.configs

        prompt = (context.edit_prompt or "").strip() or DEFAULT_EDIT_PROMPT
        weights_path = cfg.resolve_finetuned_weights()
        model_label = str(weights_path) if weights_path is not None else f"base ({cfg.qwen_model_id})"

        if cfg.qwen_mode == "mock":
            logger.info(
                "Etapa 4 (Qwen mock) usando pixelização Pillow | modelo/peso alvo=%s | N=%d imagem(ns).",
                model_label,
                len(context.output_images),
            )
            context.output_images = [self._pixelize_mock(img) for img in context.output_images]
            return context

        if cfg.qwen_mode == "local_gpu":
            logger.info(
                "Etapa 4 (Qwen GPU) iniciando inferência | modelo/peso=%s | N=%d imagem(ns).",
                model_label,
                len(context.output_images),
            )
            context.output_images = self._run_qwen_gpu(context.output_images, cfg, prompt)
            return context

        raise ValueError(f"Modo Qwen desconhecido: {cfg.qwen_mode!r}")

    @staticmethod
    def _to_rgb_on_white(img: Image.Image) -> Image.Image:
        """Converte qualquer imagem (incluindo RGBA) para RGB sobre fundo branco."""
        if img.mode == "RGB":
            return img
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(background, rgba).convert("RGB")
        return img.convert("RGB")

    @classmethod
    def _pixelize_mock(cls, img: Image.Image) -> Image.Image:
        """Simula a estilização pixel art com Pillow sem carregar modelos."""
        rgb = cls._to_rgb_on_white(img)
        small = rgb.resize((64, 64), Image.Resampling.BILINEAR)
        quantized = small.quantize(colors=32, method=Image.Quantize.MEDIANCUT).convert("RGB")
        return quantized.resize(rgb.size, Image.Resampling.NEAREST)

    @classmethod
    def _run_qwen_gpu(
        cls,
        images: list[Image.Image],
        cfg: PipelineConfig,
        prompt: str,
    ) -> list[Image.Image]:
        """Executa inferência local com `diffusers`, protegida contra uso sem GPU CUDA."""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Execução local do Qwen Image bloqueada: nenhuma GPU CUDA detectada. "
                "Passe `--mock` para executar localmente sem GPU."
            )

        try:
            from diffusers import DiffusionPipeline
        except ImportError as exc:
            raise ImportError(
                "O pacote `diffusers` não está instalado. Instale-o para usar `qwen_mode='local_gpu'`."
            ) from exc

        weights_path = cfg.resolve_finetuned_weights()
        if weights_path is not None and not weights_path.exists():
            raise FileNotFoundError(f"Peso finetunado não encontrado: {weights_path}")

        major_cc, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major_cc >= 8 else torch.float16

        pipe = None
        try:
            pipe = DiffusionPipeline.from_pretrained(
                cfg.qwen_model_id,
                cache_dir=str(cfg.qwen_cache_dir),
                torch_dtype=dtype,
            )

            if weights_path is not None:
                if weights_path.is_dir():
                    pipe.load_lora_weights(str(weights_path))
                else:
                    pipe.load_lora_weights(str(weights_path.parent), weight_name=weights_path.name)

            pipe.enable_model_cpu_offload()

            results: list[Image.Image] = []
            with torch.inference_mode():
                for img in images:
                    rgb_img = cls._to_rgb_on_white(img)
                    output = pipe(
                        image=rgb_img,
                        prompt=prompt,
                        negative_prompt=cfg.qwen_negative_prompt,
                        width=rgb_img.width,
                        height=rgb_img.height,
                        num_inference_steps=cfg.qwen_inference_steps,
                        true_cfg_scale=cfg.qwen_true_cfg_scale,
                    )
                    results.append(output.images[0])
            return results
        finally:
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
