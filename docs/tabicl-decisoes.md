# Decisões — TabICL

θ é congelado no pré-treino; o contexto é entrada de um forward pass, não dado de treino. Todo problema abaixo decorre disso.

| | Problema | Decisão | Por quê |
|---|---|---|---|
| **D1** | A API não aceita `sample_weight`, e os pesos de censura são a metodologia, não um detalhe | Pesos viram probabilidade de amostragem do contexto, estratificada por classe | Sem perda, não há onde ponderar. `p ∝ w` estima o mesmo risco; estratificar impede que a taxa-base do contexto se desloque |
| **D2** | Não existe `predict_survival_function`, de que o braço de sobrevivência inteiro depende | Só o caminho do classificador | A curva é colapsada num escalar de qualquer modo; o que ela compra é censura, já tratada em D1 |
| **D3** | O treino cresce a cada iteração e ultrapassa o contexto; memória plena não cabe | Varredura em 25/50/75/100% de `L`, um contexto por predição | Sem medir a truncagem, uma derrota é ambígua entre modelo e falta de contexto |
| **D4** | O `ColumnTransformer` existente pode competir com o pré-processamento interno | Reaproveitar o existente por inteiro | O interno só faz ordinal encoding e imputa pela média, sem indicador: mais pobre |
| **D5** | O script de tuning pressupõe hiperparâmetros e um `best_params.json` | Sem tuning | O `fit` não busca nada; o que parece knob é o orçamento de contexto, que é D3 |
| **D6** | Os scores OOF calibram o threshold e respondem por ~90% do custo | Manter `KFold(3)` | O holdout recente seria barato e correto, mas tem zero positivos por definição |
| **D7** | Scores concentrados degeneram o ajuste das Betas, e o default do pacote os afia | Não recalibrar | Transformação monótona não altera o conjunto aceito; o risco é numérico e observável em α e β |

Cobertura e `n_eff` são registrados por iteração para separar modelo fraco de contexto curto.

Ao rodar comparações, note que o cálculo de `c_bad` das estratégias 2 e 4 foi corrigido: ele misturava rótulo censurado e verdadeiro, e podia divergir. Resultados anteriores precisam ser regerados.
