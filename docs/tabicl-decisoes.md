# Decisões — TabICL

θ é congelado no pré-treino; o contexto é entrada de um forward pass, não dado de treino. Tudo decorre disso.

| | Decisão | Por quê |
|---|---|---|
| **D1** | Pesos viram probabilidade de amostragem do contexto, estratificada por classe | Sem perda, não há onde ponderar. `p ∝ w` estima o mesmo risco; estratificar preserva a taxa-base |
| **D2** | Só classificador | A curva vira escalar; o que ela compra é censura, já tratada em D1 |
| **D3** | Varredura em 25/50/75/100% de `L`, contexto único | Sem medir a truncagem, derrota é ambígua entre modelo e contexto |
| **D4** | Reaproveitar o preprocessador | O interno só ordinal-encoda e imputa pela média |
| **D5** | Sem tuning | Não há o que buscar |
| **D6** | Manter `KFold(3)` | Holdout recente tem zero positivos por definição |
| **D7** | Não recalibrar | Transformação monótona não altera o conjunto aceito |

Cobertura e `n_eff` são registrados por iteração para separar modelo fraco de contexto curto.
