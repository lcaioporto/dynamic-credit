"""
Wrapper para adequar o TabICL ao formato do scikit-learn usado nesta pipeline.

O TabICL é um modelo tabular de in-context learning: o `fit` não treina nada, apenas
memoriza o contexto, e a predição é um forward pass condicionado nele. Isso traz duas
consequências que este wrapper resolve.

1. A API não aceita `sample_weight` (verificado no tabicl 2.2.0: o termo não aparece em
   nenhum módulo do pacote). Como não há perda nem gradiente sobre os seus dados, não
   existe onde um peso por observação seria aplicado. Os pesos de censura passam então a
   governar *quais linhas entram no contexto*, via amostragem com probabilidade
   proporcional ao peso. Em esperança isso estima o mesmo risco empírico ponderado que
   LR e XGB minimizam, diferindo em variância e não em viés.

2. O contexto tem orçamento limitado, enquanto o treino cresce a cada iteração da janela
   deslizante. O wrapper limita o contexto a `max_context` linhas e expõe diagnósticos
   para que a perda de cobertura seja medida em vez de suposta.

A amostragem é estratificada por classe, com a cota de cada classe fixada na proporção
observada no treino completo. Isso é obrigatório, não preferência: todo default
confirmado recebe peso 1, enquanto bons pagadores em curso recebem pesos baixos, então
um sorteio `p ∝ w` sem estratificação enriqueceria o contexto em inadimplentes. Como a
proporção de classes no contexto é lida por um modelo de ICL como informação sobre a
taxa-base, isso inflaria as probabilidades preditas — que são justamente o que alimenta
o ajuste das Betas na definição do threshold.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def weighted_stratified_indices(
    y: np.ndarray, w: np.ndarray, size: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Sorteia `size` índices com probabilidade proporcional a `w`, preservando a proporção
    de classes de `y`.

    A cota de cada classe vem da proporção no conjunto completo, nunca da soma dos pesos:
    dentro de cada classe os pesos decidem *quais* exemplos representam a classe, jamais
    *quantos*. As sobras da divisão são distribuídas pelo método do maior resto, para que
    o total sorteado seja exatamente `size`.

    Returns:
        Índices sorteados, em ordem crescente de classe (não embaralhados entre classes).
    """
    n = len(y)
    if size >= n:
        return np.arange(n)

    classes = np.unique(y)
    counts = np.array([np.count_nonzero(y == c) for c in classes], dtype=float)

    # Cotas proporcionais, com maior resto para fechar exatamente em `size`
    raw = counts / n * size
    quota = np.floor(raw).astype(int)
    # Garante ao menos uma linha por classe presente, para o contexto nunca virar unário
    quota = np.maximum(quota, 1)
    overflow = quota.sum() - size
    if overflow > 0:
        # Retira das classes com maior cota, preservando o mínimo de 1
        order = np.argsort(-quota)
        for i in order:
            if overflow == 0:
                break
            take = min(overflow, quota[i] - 1)
            quota[i] -= take
            overflow -= take
    elif overflow < 0:
        order = np.argsort(-(raw - quota))
        for i in order[: -overflow]:
            quota[i] += 1

    chosen = []
    for c, q in zip(classes, quota):
        pool = np.flatnonzero(y == c)
        q = int(min(q, len(pool)))
        if q == 0:
            continue
        # Piso positivo: pesos nulos zerariam a probabilidade de inclusão e podem
        # inviabilizar o sorteio sem reposição quando a cota se aproxima do pool
        p = np.clip(np.asarray(w[pool], dtype=float), 1e-12, None)
        total = p.sum()
        p = p / total if np.isfinite(total) and total > 0 else None
        chosen.append(rng.choice(pool, size=q, replace=False, p=p))

    return np.concatenate(chosen)


class TabICLWeighted(ClassifierMixin, BaseEstimator):
    """
    TabICL com contexto limitado e sorteado por peso de censura.

    Aceita `sample_weight` na assinatura do `fit` por compatibilidade com o `Pipeline`
    do scikit-learn, mas não o repassa ao modelo — não há para onde. Os pesos definem a
    probabilidade de cada linha entrar no contexto.

    Args:
        max_context: Teto de linhas no contexto. `None` usa o treino inteiro.
        random_state: Semente do sorteio e do ensemble interno do TabICL.
        n_estimators: Número de views do ensemble interno. É botão de compute, não
            ajuste ao dado: baixar de 8 para 4 corta o custo pela metade.
        softmax_temperature: Temperatura da softmax do TabICL. Valores abaixo de 1
            afiam as probabilidades, o que pode degenerar o ajuste das Betas a jusante.
        device: 'cuda', 'cpu' ou None para deixar o TabICL escolher.
        n_jobs: Threads do torch durante a predição.
        offload_mode: Onde guardar o tensor de embedding por coluna, que é o gargalo de
            memória. 'auto', 'gpu', 'cpu' ou 'disk'.
        predict_batch_size: Máximo de linhas pontuadas por chamada ao modelo. O tensor
            gargalo tem forma (batch, n_rows, n_cols, embed_dim) e `n_rows` conta
            contexto *mais* queries, então um lote grande estoura a memória mesmo com
            contexto pequeno. Medido numa RTX 4090 de 16 GB: ~6,8 GB fixos mais
            0,082 GB por mil linhas somadas, ou seja ~90 mil linhas no total. Os folds
            OOF pontuam n/3 de uma vez, o que passa disso com folga nos dados reais.
            `None` desliga o loteamento.
        kv_cache: Cacheia as projeções do contexto durante o `fit`, de modo que o
            `predict` encaminhe apenas as queries. Sem isso cada bloco reencaminha
            o contexto inteiro. Medido com contexto de 30 mil e 60 mil queries:
            sem lote 5,7s e 10,5 GB; lote de 20 mil sem cache 9,8s e 9,1 GB; lote
            com 'repr' 6,2s e 7,0 GB. Daí o padrão.
    """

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

    def fit(self, X, y, sample_weight: np.ndarray | None = None) -> "TabICLWeighted":
        # Import tardio para que o módulo possa ser importado sem o tabicl instalado
        try:
            from tabicl import TabICLClassifier
        except ImportError as exc:
            raise ImportError(
                "TabICLWeighted requer o pacote `tabicl`. Instale com `pip install tabicl` "
                "(ele traz o torch como dependência)."
            ) from exc

        y = np.asarray(y)
        n = len(y)
        if n == 0:
            raise ValueError("Conjunto de treino vazio.")

        if sample_weight is None:
            w = np.ones(n, dtype=float)
        else:
            w = np.asarray(sample_weight, dtype=float)
            if len(w) != n:
                raise ValueError(
                    f"sample_weight tem {len(w)} elementos, mas y tem {n}."
                )
            if (w < 0).any():
                raise ValueError("sample_weight contém valores negativos.")

        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError(
                f"O treino contém uma única classe ({self.classes_}). "
                "O contexto precisa das duas para o modelo distinguir risco."
            )

        size = n if self.max_context is None else int(min(self.max_context, n))
        rng = np.random.default_rng(self.random_state)
        idx = weighted_stratified_indices(y, w, size, rng)

        self._record_diagnostics(y, w, idx, n)

        X_context = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]

        self.estimator_ = TabICLClassifier(
            n_estimators=self.n_estimators,
            softmax_temperature=self.softmax_temperature,
            device=self.device,
            n_jobs=self.n_jobs,
            offload_mode=self.offload_mode,
            random_state=self.random_state,
            kv_cache=self.kv_cache,
        )
        self.estimator_.fit(X_context, y[idx])
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self)

        n = len(X)
        batch = self.predict_batch_size
        if batch is None or n <= batch:
            proba = self.estimator_.predict_proba(X)
        else:
            # Pontuar em blocos NÃO reproduz exatamente o resultado de pontuar
            # tudo de uma vez: medida uma diferença de até 2e-3 nas
            # probabilidades, três ordens de grandeza acima de ruído numérico.
            # O estágio de interação entre linhas do TabICL opera sobre contexto
            # e queries em conjunto, então queries do mesmo bloco se influenciam.
            # O loteamento continua necessário — sem ele os folds OOF estouram a
            # memória nos dados reais — mas o tamanho do bloco afeta a saída e
            # precisa ser registrado junto com a seed e o tamanho de contexto.
            parts = []
            for start in range(0, n, batch):
                chunk = (X.iloc[start:start + batch] if hasattr(X, "iloc")
                         else np.asarray(X)[start:start + batch])
                parts.append(self.estimator_.predict_proba(chunk))
            proba = np.vstack(parts)

        # O TabICL ordena as colunas pelas classes que viu no contexto. A estratificação
        # garante que sejam as mesmas, mas reordenar é barato e evita um erro silencioso.
        inner = np.asarray(self.estimator_.classes_)
        if not np.array_equal(inner, self.classes_):
            order = [int(np.flatnonzero(inner == c)[0]) for c in self.classes_]
            proba = proba[:, order]
        return proba

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def _record_diagnostics(
        self, y: np.ndarray, w: np.ndarray, idx: np.ndarray, n: int
    ) -> None:
        """
        Guarda o que permite verificar depois se a limitação de contexto e a ponderação
        se comportaram como esperado. Sem isso não há como distinguir "o modelo é pior"
        de "o modelo viu 5% dos dados".
        """
        w_sum = w.sum()
        # Tamanho efetivo de Kish: quanto do histórico a ponderação de fato usa
        n_eff = float(w_sum**2 / np.square(w).sum()) if w_sum > 0 else 0.0

        y_ctx = y[idx]
        share_train = {int(c): float(np.mean(y == c)) for c in self.classes_}
        share_ctx = {int(c): float(np.mean(y_ctx == c)) for c in self.classes_}

        self.diagnostics_ = {
            "n_train": int(n),
            "n_estimators": int(self.n_estimators),
            "predict_batch_size": self.predict_batch_size,
            "kv_cache": self.kv_cache,
            "context_size": int(len(idx)),
            "coverage": float(len(idx) / n),
            "n_eff_kish": n_eff,
            "n_eff_ratio": float(n_eff / n),
            "class_share_train": share_train,
            "class_share_context": share_ctx,
            "weight_min": float(w.min()),
            "weight_median": float(np.median(w)),
            "weight_max": float(w.max()),
            # Fração das linhas pouco confiáveis que entraram no contexto: se cair a
            # quase zero, a ponderação está descartando as safras recentes por inteiro
            "low_weight_share_context": float(np.mean(w[idx] < 0.1)),
            "low_weight_share_train": float(np.mean(w < 0.1)),
        }

        print(
            f"[TabICL] contexto {len(idx)}/{n} ({100 * len(idx) / n:.1f}%) | "
            f"n_eff {n_eff:,.0f} ({100 * n_eff / n:.1f}% de n) | "
            f"classe 1: treino {share_train.get(1, 0):.4f} vs contexto {share_ctx.get(1, 0):.4f}"
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
