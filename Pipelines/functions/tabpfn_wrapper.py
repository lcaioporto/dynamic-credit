"""
Wrapper do TabPFN v3 para o formato scikit-learn usado nesta pipeline.

Mesma situação do TabICL: `fit(X, y)` sem `sample_weight` (verificado no tabpfn 8.5.0,
onde o termo não ocorre no código do classificador), então os pesos de censura governam
a composição do contexto. A mecânica compartilhada está em
`context_sampling.ContextSampledClassifier`.

O que difere do TabICL é a escala e o tratamento de ausentes. O TabPFN-3 declara
regimes validados de até 1M linhas com 200 features, via compressão de linhas e
processamento em blocos, e trata valores ausentes nativamente em vez de imputar pela
média. Nada disso dispensa medir o teto no hardware real: o limite efetivo é o menor
entre o do modelo e o da VRAM disponível.
"""

from __future__ import annotations

from Pipelines.functions.context_sampling import ContextSampledClassifier


class TabPFNWeighted(ContextSampledClassifier):
    """
    TabPFN v3 com contexto limitado e sorteado por peso de censura.

    Args:
        model_version: 'v2', 'v2.5', 'v2.6' ou 'v3'. Cada uma exige aceite de licença
            próprio na conta da Prior Labs. Os regimes diferem muito: v2 foi projetado
            para ~10 mil linhas, v2.5 para 50 mil, v3 para 1 milhão com 200 features.
            Rodar uma versão muito além do seu regime mede o modelo fora do envelope,
            não a qualidade dele.
        max_context: Teto de linhas no contexto. `None` usa o treino inteiro.
        random_state: Semente do sorteio e do ensemble interno.
        n_estimators: Views do ensemble. 'auto' deixa o pacote escalar conforme o
            tamanho do dado; um inteiro fixa e torna o custo previsível.
        softmax_temperature: Abaixo de 1 afia as probabilidades. Afeta o ajuste das
            Betas que define o threshold a jusante.
        balance_probabilities: Reequilibra a saída pela taxa-base. Mantido em False:
            a estratificação do contexto já preserva a proporção original, e
            reequilibrar duas vezes distorceria a calibração que as Betas consomem.
        device: 'cuda', 'cpu' ou 'auto'.
        n_jobs: Threads na predição.
        ignore_pretraining_limits: Necessário para contextos acima do regime de
            pré-treino; sem isso o pacote recusa a entrada.
        memory_saving_mode: Estratégia de memória do pacote. 'auto' decide pelo
            tamanho do dado.
        predict_batch_size: Linhas por chamada. Os folds OOF pontuam n/3 de uma vez, o
            que passa do orçamento de VRAM nos dados reais.
    """

    _label = "TabPFN"

    def __init__(
        self,
        model_version: str = "v3",
        max_context: int | None = None,
        random_state: int = 42,
        n_estimators: int | str = "auto",
        softmax_temperature: float = 0.9,
        balance_probabilities: bool = False,
        device: str | None = "auto",
        n_jobs: int | None = None,
        ignore_pretraining_limits: bool = True,
        memory_saving_mode: str = "auto",
        predict_batch_size: int | None = 20_000,
    ) -> None:
        self.model_version = model_version
        self.max_context = max_context
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.softmax_temperature = softmax_temperature
        self.balance_probabilities = balance_probabilities
        self.device = device
        self.n_jobs = n_jobs
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.memory_saving_mode = memory_saving_mode
        self.predict_batch_size = predict_batch_size

    def _build_estimator(self):
        try:
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
            from tabpfn.settings import settings
        except ImportError as exc:
            raise ImportError(
                "TabPFNWeighted requer o pacote `tabpfn` (`pip install tabpfn`)."
            ) from exc
        # O pacote seleciona a versão por um setting global, não por argumento do
        # construtor. Fixá-lo aqui mantém a escolha junto do estimador que a usa.
        settings.tabpfn.model_version = ModelVersion(self.model_version)
        self._label = f"TabPFN-{self.model_version}"

        return TabPFNClassifier(
            n_estimators=self.n_estimators,
            softmax_temperature=self.softmax_temperature,
            balance_probabilities=self.balance_probabilities,
            device=self.device,
            n_jobs=self.n_jobs,
            ignore_pretraining_limits=self.ignore_pretraining_limits,
            memory_saving_mode=self.memory_saving_mode,
            random_state=self.random_state,
        )
