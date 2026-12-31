"""Executor do pipeline (Chain of Responsibility modificado)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from context.pipeline_context import PipelineContext
from pipeline.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class Pipeline:
    """Recebe uma lista de classes Handler e executa `.run(context)` em ordem."""

    def __init__(self, handlers: Sequence[type[BaseHandler]]) -> None:
        self.handlers: list[type[BaseHandler]] = list(handlers)
        self._validate_handlers()

    def _validate_handlers(self) -> None:
        for handler_cls in self.handlers:
            if not isinstance(handler_cls, type) or not issubclass(handler_cls, BaseHandler):
                raise TypeError(
                    "O pipeline deve conter apenas classes que herdem de BaseHandler; "
                    f"recebido: {handler_cls!r}"
                )

    def run(self, context: PipelineContext) -> PipelineContext:
        """Instancia cada classe da lista e executa seu método `run` sequencialmente."""
        total = len(self.handlers)
        for index, handler_cls in enumerate(self.handlers, start=1):
            logger.info("[%d/%d] Executando %s...", index, total, handler_cls.__name__)
            handler = handler_cls()
            updated = handler.run(context)
            if updated is not None:
                context = updated
        return context


def run_pipeline(
    pipeline: Sequence[type[BaseHandler]],
    context: PipelineContext,
) -> PipelineContext:
    """Função utilitária que executa uma lista de classes Handler sobre o contexto."""
    return Pipeline(pipeline).run(context)
