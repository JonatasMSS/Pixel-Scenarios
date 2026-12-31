"""Contrato base para os handlers do pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod

from context.pipeline_context import PipelineContext


class BaseHandler(ABC):
    """Classe abstrata para cada etapa do Chain of Responsibility modificado.

    Diferente do padrão clássico, um handler não conhece o próximo elemento
    (`next_handler`). Ele apenas recebe, processa e devolve o `PipelineContext`.
    """

    @abstractmethod
    def run(self, context: PipelineContext) -> PipelineContext:
        """Executa a etapa sobre o contexto compartilhado."""
        raise NotImplementedError
