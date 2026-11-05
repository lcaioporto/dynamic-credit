# Runbook — execução, monitoramento e resultados

Comandos usados para rodar a simulação temporal com os modelos fundacionais, monitorá-la
e produzir os gráficos. Inclui as armadilhas que custaram tempo, porque elas reaparecem.

`$F` é o caminho do parquet processado. Nos exemplos abaixo aponta para o fixture; para
o experimento real, aponte para `../data/LCData_accptd-processed.parquet` (o default).

---

## 1. Ambiente

```bash
pip install -r requirements.txt          # inclui tabicl; tabpfn e instalado a parte
pip install tabpfn                        # v2, v2.5, v2.6 e v3 no mesmo pacote
```

O TabPFN exige **aceite de licença por versão** numa conta da Prior Labs, além da API
key. Ter a chave não basta: cada geração tem sua própria licença a aceitar em
`https://ux.priorlabs.ai` → aba *Licenses*.

```bash
cat > .env <<'EOF'
TABPFN_TOKEN=<sua-chave>
EOF
chmod 600 .env
set -a; source .env; set +a                # carrega no shell atual
```

`.env` está no `.gitignore`. O pacote também o lê nativamente (`env_prefix="TABPFN_"`),
então `TABPFN_MODEL_VERSION=v2` ali dentro funciona como alternativa ao flag.

Diagnóstico de token e licenças, sem baixar pesos:

```bash
python3 -c "
import tabpfn.browser_auth as ba
from tabpfn.settings import settings
api = settings.tabpfn.auth_api_url; tok = ba.get_cached_token()
print('token valido:', ba.verify_token(tok, api))
for r in ('tabpfn_2_5','tabpfn_2_6','tabpfn_3'):
    lv = ba._get_license_name(r)
    print(f'  {lv}: {ba.check_license_accepted(tok, api, lv)}')"
```

---

## 2. Fixture para verificação

Os dados reais ficam fora do repositório e exigem conta no Kaggle, o que impede
verificar uma mudança num checkout limpo.

```bash
python3 scripts/make_fixture.py --out /tmp/fixture.parquet
```

Determinístico pela seed: rodadas diferentes continuam comparáveis. Valida o
encanamento, não a qualidade dos modelos — o sinal é plantado à mão.

---

## 3. Dados reais

Os scripts de `Preprocess/` esperam `../data/` (irmão do repositório) e usam caminhos
fixos, então a ordem importa.

```bash
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

python3 Preprocess/download.py          # baixa 1,26 GB para o cache do kagglehub

CACHE=~/.cache/kagglehub/datasets/wordsforthewise/lending-club/versions/3
mkdir -p ../data
ln -f "$CACHE/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv" ../data/

python3 Preprocess/save_as_parquet.py   # -> ../data/LCData_accptd.parquet (314 MB)
python3 Preprocess/prep.py              # -> ../data/LCData_accptd-processed.parquet (113 MB)
```

Na página de Settings do Kaggle, use **Create Legacy API Key**, não **Generate New
Token**. Os API Tokens novos exigem `kagglehub >= 0.4.1` e o `requirements.txt` pina a
0.3.13, que só lê o formato legado — o token novo passa despercebido e o download falha
por falta de credencial.

O `download.py` não move nada: deposita no cache e imprime o caminho. O
`save_as_parquet.py` lê `../data/accepted_2007_to_2018Q4.csv` fixo, daí o `ln`. Hardlink
em vez de `cp` porque o CSV tem 1,6 GB e o cache do kagglehub já guarda uma cópia.

Conferência do resultado, que bate com o comentário em `pipe_sa_clf.py`:

```bash
python3 -c "
import polars as pl
df = pl.read_parquet('../data/LCData_accptd-processed.parquet')
print(df.shape); print(df['label'].value_counts().sort('label'))"
# (1342997, 72) | label 0: 1.076.751, label 1: 266.246
```

**Separe as saídas do fixture antes da primeira rodada real.** O `plot_final_run.py`
descobre o que existe no diretório em vez de assumir, então resultado sintético e real
convivem na mesma figura sem nenhum aviso:

```bash
mv Postprocess/final_run_out      Postprocess/final_run_out_fixture
mv Postprocess/final_run_graphics Postprocess/final_run_graphics_fixture
```

Reserve espaço em disco: além dos JSONs, cada iteração grava seu recorte de treino em
`iterations/*.parquet`. No fixture isso deu 596 MB; no dado real, com 1,3 M de linhas,
cresce na mesma proporção.

---

## 4. Tuning dos clássicos

Pré-requisito de `pipe_sa_clf.py` sem `--manual_params`: LR, XGB, CPH e RSF leem
`Tuning/tuning_out/{OOT,OOS}/{with_sw,no_sw}/<modelo>/best_params.json` e o script aborta
com `FileNotFoundError` se faltar. TabICL e TabPFN não têm hiperparâmetros a tunar e
nunca leem esse diretório.

Por isso o tuning não é opcional numa comparação. `--manual_params` usa uma grade
hardcoded leve, feita para teste rápido: ela handicapa só o lado clássico, e qualquer
vantagem dos modelos fundacionais ficaria confundida com baseline mal ajustado.

```bash
cat > /tmp/tuning_serie.sh <<'EOF'
set -u
cd /home/luiz/unicamp/ic/dynamic-credit
PY=.venv/bin/python
$PY -u Tuning/tuning_script.py --oot --skip_rsf > /tmp/tuning_clf_cph.log 2>&1 \
  && echo "ok LR/XGB/CPH" || echo "FALHOU LR/XGB/CPH"
$PY -u Tuning/tuning_script.py --oot --only_rsf > /tmp/tuning_rsf.log 2>&1 \
  && echo "ok RSF" || echo "FALHOU RSF"
echo CONCLUIDO
EOF
nohup bash /tmp/tuning_serie.sh > /tmp/tuning_status.log 2>&1 &
```

Os dois flags compõem sem sobreposição — `--skip_rsf` mantém o CPH, `--only_rsf` roda só
o RSF — então partir em dois não repete trabalho e tira o modelo caro do caminho crítico.
Em série pelo mesmo motivo da seção 5: dois processos disputando a GPU derrubam o
XGBoost no meio.

`RandomizedSearchCV` com `n_iter=100` e `n_jobs=-1`, na janela `2012-09-01` a
`2014-08-01` (o README diz `2014-05-01`; quem manda é `X_train_end_date` no código).
Scorer `roc_auc` para LR e XGB, AUSC para CPH e RSF.

Sem `--no_sw` a saída vai para `.../with_sw/`. Reproduzir os dashboards de comparação de
sample weights exige a trilha dupla: tunar e rodar a pipeline também com `--no_sw`.

Acompanhar e conferir o que ficou pronto:

```bash
grep -E 'Fitting RS|Best params' /tmp/tuning_clf_cph.log | tail -5
find Tuning/tuning_out -name best_params.json | sort
```

---

## 5. Rodar

Uma invocação cobre as duas estratégias de threshold (18 iterações cada).

```bash
# clássicos (LR, CPH, XGB). --manual_params dispensa os JSONs de tuning
python3 Pipelines/pipe_sa_clf.py --oot --manual_params --skip_rsf --input_path $F

# RSF isolado, que é o mais caro
python3 Pipelines/pipe_sa_clf.py --oot --only_rsf --manual_params --input_path $F

# TabICL, um contexto por invocação
python3 Pipelines/pipe_sa_clf.py --oot --only_tabicl --input_path $F \
    --context_size 30000 --tabicl_n_estimators 4

# TabPFN, escolhendo a geração
python3 Pipelines/pipe_sa_clf.py --oot --only_tabpfn --input_path $F \
    --tabpfn_version v3 --context_size 30000 --tabicl_n_estimators 4
```

Cada tamanho de contexto escreve em seu próprio diretório (`.../ctx30000/`), então a
varredura não sobrescreve a si mesma.

**Rode em série, nunca em paralelo.** Processos concorrentes disputam a GPU e o
XGBoost morre no meio com `cudaErrorDevicesUnavailable`, perdendo o trabalho já feito.

```bash
cat > /tmp/serie.sh <<'EOF'
set -u
cd /home/luiz/unicamp/ic/dynamic-credit
set -a; source .env; set +a
F=/tmp/fixture.parquet
for N in 10000 20000 30000; do
  timeout 21600 python3 Pipelines/pipe_sa_clf.py --oot --only_tabpfn --input_path $F \
    --tabpfn_version v3 --context_size $N --tabicl_n_estimators 4 \
    > /tmp/log_v3_$N.log 2>&1 && echo "ok v3 ctx$N" || echo "FALHOU v3 ctx$N"
done
echo CONCLUIDO
EOF
nohup bash /tmp/serie.sh > /tmp/serie_status.log 2>&1 &
```

Dimensione o `timeout` **depois** de medir uma iteração. Um teto curto demais mata a
rodada antes do `save_results` e o trabalho inteiro se perde sem gravar nada.

---

## 6. Monitorar

Vigie o **diretório de saída**, não um log de status. `echo` redirecionado por `nohup` é
bufferizado em bloco: as linhas podem ficar no buffer e sumir se o processo for morto,
e aí o log mente por omissão enquanto os resultados já existem em disco.

```bash
watch -n 60 'find Postprocess/final_run_out -name "*_output.json" | sed "s|.*/OOT/||" | sort'
```

Progresso dentro de uma rodada (o `print` do Python também é bufferizado, então o
contador atrasa):

```bash
grep -c 'Progress:' /tmp/log_v3_30000.log       # de 36 (18 iterações x 2 estratégias)
grep -E '\[TabICL\]|\[TabPFN' /tmp/log_v3_30000.log | tail -1
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
```

---

## 7. Parar com segurança

**Não use `pkill -f`.** O padrão de busca aparece na linha de comando do próprio shell
que executa o `pkill`, então ele se mata junto — e o `SIGKILL` em processos no meio de
operações CUDA deixa o driver em estado inválido, exigindo `sudo nvidia-smi -r` ou
reboot. Use `SIGTERM`, mirando por PID, de um script cujo nome não case com o padrão:

```bash
cat > /tmp/parar.py <<'EOF'
import os, signal, time
ALVOS = ("pipe" + "_sa_clf",)          # concatenado para não casar consigo mesmo
def achar():
    me, out = os.getpid(), []
    for pid in os.listdir('/proc'):
        if not pid.isdigit() or int(pid) == me: continue
        try: cmd = open(f'/proc/{pid}/cmdline','rb').read().decode(errors='ignore')
        except OSError: continue
        if any(a in cmd for a in ALVOS) and 'parar' not in cmd: out.append(int(pid))
    return out
alvos = achar(); print("parando:", alvos or "nada")
for p in alvos:
    try: os.kill(p, signal.SIGTERM)
    except OSError: pass
time.sleep(6); print("restantes:", achar() or "nenhum")
EOF
python3 /tmp/parar.py
python3 -c "import torch; torch.zeros(1,device='cuda'); print('CUDA OK')"
```

---

## 8. Gráficos e resumo

```bash
python3 Postprocess/plot_final_run.py                 # OOT / with_sw por padrão
python3 Postprocess/plot_final_run.py --mode OOS --sw no_sw

# Comparação final: tira da figura os contextos da varredura de saturação
python3 Postprocess/plot_final_run.py --exclude \
    'TabICL (10k)' 'TabICL (20k)' 'TabICL (30k)' 'TabPFN-v3 (10k)'
```

Descobre o que existe em vez de assumir, então uma rodada parcial também gera gráficos.
Saída em `Postprocess/final_run_graphics/{modo}/{sw}/`.

`--exclude` casa por substring no rótulo (`Modelo (Nk)`, como na legenda) e só filtra a figura — os
JSONs ficam intactos, porque cada um custou horas de GPU e a varredura de contexto
continua sendo evidência, ainda que fora do gráfico de comparação.

Quadro numérico por estratégia:

```bash
python3 - <<'EOF'
import json, glob, numpy as np
for ts in ('ts2','ts4'):
    linhas = []
    for p in glob.glob(f'Postprocess/final_run_out/OOT/*/{ts}/with_sw/**/*_output.json', recursive=True):
        d = json.load(open(p)); pa = p.split('/')
        nome = pa[3] + (f" {pa[6]}" if len(pa) > 7 else "")
        linhas.append((nome, np.median(d['ROC_AUC_values']),
                       np.median(d['acceptance_rate_values']),
                       d['model_sim_cumulative_profits'][-1]))
    print(f"\n--- {ts} ---")
    print(f"{'modelo':<22} {'AUC med':>9} {'aceit':>7} {'lucro sim':>11}")
    for n, a, ac, mp in sorted(linhas, key=lambda r: -r[3]):
        print(f"{n:<22} {a:>9.4f} {ac:>7.3f} {mp:>11,.0f}")
EOF
```

Diagnósticos de contexto, gravados por iteração pelos modelos fundacionais:

```bash
python3 -c "
import json
d = json.load(open('Postprocess/final_run_out/OOT/TabPFN-v3/ts2/with_sw/ctx30000/TabPFN-v3_output.json'))
for i in (0, 17):
    r = d['context_diagnostics'][i]
    print(f\"it{i}: contexto {r['context_size']:,}/{r['n_train']:,} \"
          f\"({r['coverage']:.1%}) | n_eff {r['n_eff_ratio']:.1%}\")"
```

---

## 9. Recuperar saídas perdidas

`save_results` imprime o `model_output` inteiro no stdout **antes** de gravar, então o
log de uma rodada apagada ainda permite reconstruir a saída. Só o `context_diagnostics`
se perde, porque não passa pelo print.

```bash
python3 - <<'EOF'
import re, json, ast, os
LOG, MODELO, CTX = '/tmp/log_v3_30000.log', 'TabPFN-v3', 30000
txt = open(LOG, encoding='utf-8', errors='ignore').read()
for bloco in re.findall(r'=+ MODEL OUTPUT =+\n(.*?)\n=+\n', txt, re.S):
    d = {}
    for linha in bloco.splitlines():
        m = re.match(r'^(\w+): (.*)$', linha)
        if not m: continue
        k, v = m.groups()
        # Logs anteriores a esta correcao trazem `np.float64(...)` em volta de cada
        # numero, que o literal_eval nao avalia. Desembrulhar antes evita que o campo
        # vire string silenciosamente e quebre os graficos mais tarde.
        v = re.sub(r'np\.\w+\(([^)]*)\)', r'\1', v)
        try: d[k] = ast.literal_eval(v)
        except Exception:
            print(f'  AVISO: nao consegui avaliar {k}, mantido como texto')
            d[k] = v
    out = f"Postprocess/final_run_out/OOT/{MODELO}/ts{d['strategy_value']}/with_sw/ctx{CTX}"
    os.makedirs(out, exist_ok=True)
    json.dump(d, open(f'{out}/{MODELO}_output.json', 'w'), indent=4)
    print('recuperado', out)
EOF
```

---

## 10. Medir o teto de contexto

O limite efetivo é o **menor** entre o envelope do modelo e a VRAM disponível. Meça
antes de escolher o contexto, escalando por baixo em vez de forçar até estourar — um
`OutOfMemory` em CUDA pode deixar o driver ruim.

```bash
python3 - <<'EOF'
import time, gc, numpy as np, torch
from tabicl import TabICLClassifier
D, NQ = 69, 25_000
rng = np.random.default_rng(0)
pts = []
for n in (5_000, 10_000, 20_000, 30_000):
    X = rng.normal(size=(n + NQ, D)).astype(np.float32)
    y = (rng.random(n) < 0.2).astype(int)
    m = TabICLClassifier(n_estimators=4, device='cuda', offload_mode='gpu', random_state=42)
    torch.cuda.reset_peak_memory_stats()
    t = time.time(); m.fit(X[:n], y); m.predict_proba(X[n:]); torch.cuda.synchronize()
    v = torch.cuda.max_memory_allocated() / 2**30
    pts.append((n, v)); print(f"{n:>7,}: {time.time()-t:5.1f}s  {v:5.2f} GB")
    m = X = y = None; gc.collect(); torch.cuda.empty_cache()
var, fixo = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
print(f"\nVRAM = {fixo:.2f}G + {var*1e3:.4f}G por mil linhas")
EOF
```

Envelope declarado de cada modelo, lido do próprio pacote:

```bash
grep -A1 "def _get_v2_config\|def _get_v2_5_config" \
     $(python3 -c "import tabpfn,os;print(os.path.dirname(tabpfn.__file__))")/inference_config.py \
     | grep MAX_NUMBER
```

Atenção: o wrapper passa `ignore_pretraining_limits=True`, necessário para o v3 aceitar
contextos grandes, mas isso **silencia** o aviso de extrapolação. Confira o regime à mão
antes de comparar — o TabPFN v2 teto em 10.000 amostras, o v2.5 em 50.000.
