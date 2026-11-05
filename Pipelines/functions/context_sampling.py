"""
Base compartilhada pelos modelos fundacionais tabulares desta pipeline.

TabICL e TabPFN são modelos de in-context learning: o `fit` não treina, apenas memoriza
um contexto, e a predição é um forward pass condicionado nele. Os dois expõem
`fit(X, y)` sem `sample_weight` — verificado no tabicl 2.1.1 e no tabpfn 8.5.0, onde o
termo não aparece em nenhum módulo. Como não há perda nem gradiente sobre os dados do
usuário, não existe onde um peso por observação seria aplicado.

Os pesos de censura passam então a governar *quais linhas entram no contexto*, via
amostragem com probabilidade proporcional ao peso. Em esperança isso estima o mesmo
risco empírico ponderado que LR e XGBoost minimizam, diferindo em variância e não em
viés. A amostragem é estratificada por classe com a cota fixada na proporção observada
no treino: como todo default confirmado recebe peso 1 enquanto bons pagadores em curso
recebem pesos baixos, um sorteio sem estratificação enriqueceria o contexto em
inadimplentes, e um modelo de ICL lê a proporção de classes do contexto como informação
sobre a taxa-base.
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
    """
    n = len(y)
    if size >= n:
        return np.arange(n)

    classes = np.unique(y)
    counts = np.array([np.count_nonzero(y == c) for c in classes], dtype=float)

    raw = counts / n * size
    quota = np.floor(raw).astype(int)
    # Ao menos uma linha por classe presente, para o contexto nunca virar unário
    quota = np.maximum(quota, 1)
    overflow = quota.sum() - size
    if overflow > 0:
        for i in np.argsort(-quota):
            if overflow == 0:
                break
            take = min(overflow, quota[i] - 1)
            quota[i] -= take
            overflow -= take
    elif overflow < 0:
        for i in np.argsort(-(raw - quota))[: -overflow]:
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


class ContextSampledClassifier(ClassifierMixin, BaseEstimator):
    """
    Base para wrappers de modelos fundacionais tabulares.

    Aceita `sample_weight` na assinatura do `fit` por compatibilidade com o `Pipeline`
    do scikit-learn, mas não o repassa — não há para onde. Subclasses implementam
    `_build_estimator()` devolvendo o estimador subjacente já configurado.
    """

    #: nome usado nas mensagens de diagnóstico
    _label = "FM"

    def _build_estimator(self):
        raise NotImplementedError

    def fit(self, X, y, sample_weight: np.ndarray | None = None):
        y = np.asarray(y)
        n = len(y)
        if n == 0:
            raise ValueError("Conjunto de treino vazio.")

        if sample_weight is None:
            w = np.ones(n, dtype=float)
        else:
            w = np.asarray(sample_weight, dtype=float)
            if len(w) != n:
                raise ValueError(f"sample_weight tem {len(w)} elementos, mas y tem {n}.")
            if (w < 0).any():
                raise ValueError("sample_weight contém valores negativos.")

        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError(
                f"O treino contém uma única classe ({self.classes_}). "
                "O contexto precisa das duas para o modelo distinguir risco."
            )

        size = n if self.max_context is None else int(min(self.max_context, n))
        idx = weighted_stratified_indices(y, w, size, np.random.default_rng(self.random_state))
        self._record_diagnostics(y, w, idx, n)

        X_context = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
        self.estimator_ = self._build_estimator()
        self.estimator_.fit(X_context, y[idx])
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self)

        n = len(X)
        batch = self.predict_batch_size
        if batch is None or n <= batch:
            proba = self.estimator_.predict_proba(X)
        else:
            # Pontuar em blocos NÃO reproduz exatamente o resultado de pontuar tudo de
            # uma vez: medida uma diferença de até 2e-3 nas probabilidades, três ordens
            # de grandeza acima de ruído numérico. O estágio de interação entre linhas
            # opera sobre contexto e queries em conjunto, então queries do mesmo bloco
            # se influenciam. O loteamento continua necessário — sem ele os folds OOF
            # estouram a memória nos dados reais — mas o tamanho do bloco afeta a saída
            # e é registrado nos diagnósticos junto com a seed e o contexto.
            parts = []
            for start in range(0, n, batch):
                chunk = (X.iloc[start:start + batch] if hasattr(X, "iloc")
                         else np.asarray(X)[start:start + batch])
                parts.append(self.estimator_.predict_proba(chunk))
            proba = np.vstack(parts)

        inner = np.asarray(self.estimator_.classes_)
        if not np.array_equal(inner, self.classes_):
            order = [int(np.flatnonzero(inner == c)[0]) for c in self.classes_]
            proba = proba[:, order]
        return proba

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def _record_diagnostics(self, y, w, idx, n) -> None:
        """
        Guarda o que permite distinguir depois "o modelo é pior" de "o modelo viu menos
        dados" — sem isso, um resultado fraco é ambíguo entre as duas causas.
        """
        w_sum = w.sum()
        n_eff = float(w_sum**2 / np.square(w).sum()) if w_sum > 0 else 0.0
        y_ctx = y[idx]
        share_train = {int(c): float(np.mean(y == c)) for c in self.classes_}
        share_ctx = {int(c): float(np.mean(y_ctx == c)) for c in self.classes_}

        self.diagnostics_ = {
            "model": self._label,
            "n_train": int(n),
            "context_size": int(len(idx)),
            "coverage": float(len(idx) / n),
            "n_eff_kish": n_eff,
            "n_eff_ratio": float(n_eff / n),
            "predict_batch_size": self.predict_batch_size,
            "class_share_train": share_train,
            "class_share_context": share_ctx,
            "weight_min": float(w.min()),
            "weight_median": float(np.median(w)),
            "weight_max": float(w.max()),
            # Se cair a quase zero, a ponderação está descartando as safras recentes
            "low_weight_share_context": float(np.mean(w[idx] < 0.1)),
            "low_weight_share_train": float(np.mean(w < 0.1)),
        }

        print(
            f"[{self._label}] contexto {len(idx):,}/{n:,} ({100 * len(idx) / n:.1f}%) | "
            f"n_eff {n_eff:,.0f} ({100 * n_eff / n:.1f}% de n) | "
            f"classe 1: treino {share_train.get(1, 0):.4f} vs contexto {share_ctx.get(1, 0):.4f}"
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
