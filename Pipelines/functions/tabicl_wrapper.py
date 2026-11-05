"""
Wrapper do TabICL v2 para o formato scikit-learn usado nesta pipeline.

A mecânica de amostragem de contexto, os diagnósticos e o loteamento de queries vivem em
`context_sampling.ContextSampledClassifier`, compartilhados com o wrapper do TabPFN.
Aqui ficam apenas os parâmetros próprios do TabICL.
"""

from __future__ import annotations

from Pipelines.functions.context_sampling import (  # noqa: F401  (re-export)
    ContextSampledClassifier,
    weighted_stratified_indices,
)


class TabICLWeighted(ContextSampledClassifier):
    """
    TabICL v2 com contexto limitado e sorteado por peso de censura.

    Args:
        max_context: Teto de linhas no contexto. `None` usa o treino inteiro.
        random_state: Semente do sorteio e do ensemble interno.
        n_estimators: Views do ensemble interno. Botão de compute, não ajuste ao dado.
        softmax_temperature: Abaixo de 1 afia as probabilidades, o que pode degenerar o
            ajuste das Betas a jusante.
        device: 'cuda', 'cpu' ou None.
        n_jobs: Threads do torch na predição.
        offload_mode: Onde guardar o tensor de embedding por coluna, o gargalo de
            memória. 'auto', 'gpu', 'cpu' ou 'disk'.
        predict_batch_size: Linhas por chamada ao modelo. O tensor gargalo tem forma
            (batch, n_rows, n_cols, embed_dim) e `n_rows` conta contexto *mais* queries.
            Medido numa RTX 4090 de 16 GB com 69 colunas: ~6,8 GB fixos mais 0,082 GB
            por mil linhas somadas.
        kv_cache: Cacheia as projeções do contexto no `fit`, para o `predict` encaminhar
            só as queries. Com contexto de 30 mil e 60 mil queries: sem lote 5,7s e
            10,5 GB; lote de 20 mil sem cache 9,8s e 9,1 GB; lote com 'repr' 6,2s e
            7,0 GB. Daí o padrão.
    """

    _label = "TabICL"

    def __init__(
        self,
        max_context: int | None = None,
        random_state: int = 42,
        n_estimators: int = 8,
        softmax_temperature: float = 0.9,
        device: str | None = None,
        n_jobs: int | None = None,
        offload_mode: str = "auto",
        predict_batch_size: int | None = 20_000,
        kv_cache: bool | str = "repr",
    ) -> None:
        self.max_context = max_context
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.softmax_temperature = softmax_temperature
        self.device = device
        self.n_jobs = n_jobs
        self.offload_mode = offload_mode
        self.predict_batch_size = predict_batch_size
        self.kv_cache = kv_cache

    def _build_estimator(self):
        # Import tardio para o módulo ser importável sem o tabicl instalado
        try:
            from tabicl import TabICLClassifier
        except ImportError as exc:
            raise ImportError(
                "TabICLWeighted requer o pacote `tabicl` (`pip install tabicl`)."
            ) from exc
        return TabICLClassifier(
            n_estimators=self.n_estimators,
            softmax_temperature=self.softmax_temperature,
            device=self.device,
            n_jobs=self.n_jobs,
            offload_mode=self.offload_mode,
            random_state=self.random_state,
            kv_cache=self.kv_cache,
        )
