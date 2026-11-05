# Log de comandos no cluster RECOD.AI

Todos os comandos executados no cluster (ou que enviam arquivos para ele), na ordem.
O acesso é por `ssh headnode`, que salta pelo `recod` com o usuário `lnascimento` (ver `~/.ssh/config`).
Nas saídas abaixo foi omitido o banner de boas-vindas do login node.

---

## 2026-11-03

### 1. Reconhecimento do cluster (somente leitura)

```bash
ssh headnode 'hostname; sinfo; squeue -u $USER; ls -la ~; df -h ~ | tail -1; which python3 conda; python3 --version; ls ~/miniconda3'
```

O home estava vazio, sem conda, com Python 3.9.21. As partições h100 e rtx5000 estavam em `down`.

```bash
ssh headnode 'sinfo -N -O "NodeList:8,Partition:12,StateLong:10,Gres:40,GresUsed:50,CPUsState:16,Memory:10,AllocMem:10"; squeue -o "%.8i %.10P %.10u %.2t %.10M %.6D %R %b"'
```

Só o p5000 (dl-09) estava totalmente ocioso. O a5000 (dl-06) tinha as GPUs 0 e 2 livres e
nenhum job na fila, e foi o escolhido, com **1 GPU**.

### 2. Sondagem do nó dl-06 (job interativo de 5 min, 1 GPU)

```bash
ssh headnode 'srun --partition=a5000 --gres=gpu:1 --cpus-per-task=2 --mem=4G --time=00:05:00 bash -c "hostname; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv; nvidia-smi | grep CUDA; curl -sS -o /dev/null -w \"hf:%{http_code}\n\" --max-time 15 https://huggingface.co; curl -sS -o /dev/null -w \"pypi:%{http_code}\n\" --max-time 15 https://pypi.org/simple/; df -h /tmp | tail -1"'
```

O nó tem RTX A5000 de 24 GB e driver 570.181, que suporta no máximo CUDA 12.8. **O nó de
computação não tem internet**, o DNS falha para huggingface.co e pypi.org.

### 3. Internet no headnode (somente leitura)

```bash
ssh headnode 'for u in https://pypi.org/simple/ https://download.pytorch.org/whl/cu128/torch/ https://huggingface.co https://repo.anaconda.com https://api.priorlabs.ai; do curl -sS -o /dev/null -w "$u %{http_code}\n" --max-time 15 $u; done; nproc; free -g | head -2'
```

Todos responderam 200. A instalação acontece no headnode. Os pesos dos modelos são copiados
antes para o home, que é NFS e aparece nos nós de computação.

### 4. Envio de código, dados e pesos (rsync local → cluster)

```bash
# código: árvore de trabalho atual, incluindo mudanças não commitadas
rsync -az --info=stats1 \
  --exclude=.venv --exclude=.git --exclude=Postprocess/final_run_out --exclude=Postprocess/final_run_graphics \
  --exclude=logs --exclude='How To - Use the cluster RECOD.AI.md' --exclude=.env --exclude=__pycache__ --exclude='*.pkl' \
  ./ headnode:~/dynamic-credit/

# dados processados (113 MB)
rsync -az ../data/LCData_accptd-processed.parquet headnode:~/data/

# pesos (a 1a tentativa do HF falhou porque ~/.cache/huggingface/hub não existia)
ssh headnode 'mkdir -p ~/.cache/huggingface/hub ~/.cache/tabpfn'
rsync -a ~/.cache/huggingface/hub/models--jingang--TabICL headnode:~/.cache/huggingface/hub/
rsync -a ~/.cache/tabpfn/tabpfn-v3-classifier-v3_default.ckpt headnode:~/.cache/tabpfn/

# conferência
ssh headnode 'ls -laL ~/.cache/tabpfn; find ~/.cache/huggingface -type f -o -type l | head; du -shL ~/.cache/huggingface'
```

Ficaram de fora o `.env`, o token do TabPFN (`~/.cache/tabpfn/auth_token`), o `.git`, o `.venv`
e os resultados locais. O TabPFN só checa a licença ao baixar pesos, então com o ckpt no cache
ele carrega offline.

### 5. Setup do ambiente conda

Arquivos enviados:

```bash
scp req_cluster.txt headnode:~/dynamic-credit/req_cluster.txt
scp setup_env.sh    headnode:~/setup_env.sh
```

`req_cluster.txt` = `pip freeze` do `.venv` local sem `torch`, `nvidia-*`, `cuda-*` e `triton`
(o torch cu128 traz as próprias versões desses).

`~/setup_env.sh`:

```bash
set -euo pipefail
mkdir -p ~/miniconda3 ~/slurm
if [ ! -x ~/miniconda3/bin/conda ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
  bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
  rm ~/miniconda3/miniconda.sh
fi
source ~/miniconda3/bin/activate
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true
conda env list | grep -q '^dcredit ' || conda create -y -q -n dcredit python=3.10.13
conda activate dcredit
pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -q -r ~/dynamic-credit/req_cluster.txt
python -c "import torch, tabicl, tabpfn, xgboost; print('torch', torch.__version__, torch.version.cuda, '| tabpfn', tabpfn.__version__)"
echo SETUP_OK
```

1a execução, em background e **interrompida a pedido**:

```bash
ssh headnode 'bash ~/setup_env.sh > ~/setup_env.log 2>&1; tail -15 ~/setup_env.log'
```

Chegou a instalar o Miniconda e criar o env `dcredit`, e parou durante o `pip install torch`.
O encerramento foi feito assim:

```bash
ssh headnode 'ps -u $USER -o pid,etime,cmd'      # achou PIDs 1853681, 1853682, 1854123
ssh headnode 'kill -TERM 1854123 1853682 1853681; sleep 3; ps -u $USER -o pid,cmd | grep -E "setup_env|pip" | grep -v grep || echo "nenhum processo de setup restante"'
```

2a execução, em primeiro plano e em etapas, cada uma com `timeout 570` remoto para não deixar
processo órfão:

```bash
# torch para CUDA 12.8 (driver 570)
ssh headnode 'timeout 570 bash -c "source ~/miniconda3/bin/activate && conda activate dcredit && pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -3"; echo "exit=$?"'
# -> torch-2.11.0+cu128, exit=0

# demais dependências nas versões do .venv local
ssh headnode 'timeout 570 bash -c "source ~/miniconda3/bin/activate && conda activate dcredit && pip install -r ~/dynamic-credit/req_cluster.txt 2>&1 | tail -4 && pip check | head; python -c \"import torch, tabicl, tabpfn, xgboost; ...\""; echo "exit=$?"'
# -> instalação ok, "No broken requirements found"
# -> o import quebrou com "Illegal instruction" (exit=132): a CPU do headnode não tem AVX2,
#    que o polars exige. Só o headnode é afetado; os comandos Python rodam nos nós.

# verificação no nó de computação (srun interativo, 5 min, 1 GPU)
ssh headnode 'timeout 570 srun --partition=a5000 --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:05:00 bash -c "grep -o -m1 avx2 /proc/cpuinfo; source ~/miniconda3/bin/activate && conda activate dcredit && HF_HUB_OFFLINE=1 python -c \"import torch, polars, tabicl, tabpfn, xgboost; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0)); ...\""'
# -> avx2 presente; torch 2.11.0+cu128 12.8, cuda True, NVIDIA RTX A5000.
#    Todos os imports passaram. O erro final veio do meu print (tabicl não tem __version__).
```

### 6. Job de medição de contexto (enviado, ainda NÃO submetido)

```bash
ssh headnode 'mkdir -p ~/jobs ~/slurm'
scp probe.sbatch probe_context.py headnode:~/jobs/
```

`~/jobs/probe.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=dc_probe
#SBATCH --output=/home/lnascimento/slurm/dc_probe_%j.out
#SBATCH --error=/home/lnascimento/slurm/dc_probe_%j.err
#SBATCH --partition=a5000
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
source ~/miniconda3/bin/activate
conda activate dcredit
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd ~/dynamic-credit
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -u ~/jobs/probe_context.py
```

O `~/jobs/probe_context.py` mede tempo e pico de VRAM de TabICL e TabPFN-v3 com os wrappers da
pipeline (`n_estimators=4`, 69 features, 20k queries) para contextos de 30k a 200k. Ele para
quando a VRAM projetada passa de 90% da placa.

---

Submissão, autorizada pelo usuário:

```bash
ssh headnode 'cat ~/jobs/probe.sbatch; sbatch ~/jobs/probe.sbatch; sleep 5; squeue -u $USER -o "%.8i %.10P %.10j %.2t %.10M %R"'
# -> Submitted batch job 125915, estado R em dl-06
```

Acompanhamento:

```bash
ssh headnode 'squeue -u $USER; cat ~/slurm/dc_probe_125915.out; tail -5 ~/slurm/dc_probe_125915.err'
```

Espera em primeiro plano, até 9 min:

```bash
ssh headnode 'timeout 540 bash -c "until grep -q PROBE_DONE ~/slurm/dc_probe_125915.out || ! squeue -h -j 125915 | grep -q .; do sleep 20; done"; cat ~/slurm/dc_probe_125915.out'
```

O job terminou em cerca de 8 min, sem nada no `.err`. Cada medida é um fit mais 20k queries,
com dados sintéticos.

| Contexto | TabICL tempo | TabICL VRAM | TabPFN-v3 tempo | TabPFN-v3 VRAM |
|---:|---:|---:|---:|---:|
| 30k | 11,0 s | 14,2 GB | 12,5 s | 1,1 GB |
| 50k | 14,0 s | 15,5 GB | 16,9 s | 1,2 GB |
| 75k | 22,7 s | 17,2 GB | 29,3 s | 1,4 GB |
| 100k | 32,8 s | 19,1 GB | 44,9 s | 1,8 GB |
| 150k | pulado (projeção de 22,5 GB) | | 87,5 s | 2,6 GB |
| 200k | | | 141,2 s | 3,3 GB |

### 7. Experimentos de contexto 100k (TabICL e TabPFN-v3, with_sw e no_sw)

O usuário escolheu 100k nos dois modelos. Os flags são os mesmos das rodadas locais de 30k
(`--oot --tabicl_n_estimators 4`), mudando só `--context_size`. Os jobs rodam encadeados com
`--dependency=afterany`, então só um ocupa GPU por vez.

`~/jobs/run_fm.sbatch` (versão final):

```bash
#!/bin/bash
#SBATCH --output=/home/lnascimento/slurm/%x_%j.out
#SBATCH --error=/home/lnascimento/slurm/%x_%j.err
#SBATCH --partition=a5000
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# Uso: sbatch --job-name=<nome> --time=<limite> run_fm.sbatch <tabicl|tabpfn> <with_sw|no_sw> <contexto>
set -eo pipefail
MODEL=$1; SW=$2; CTX=$3
# o activate do conda le os argumentos posicionais do script; limpa antes
set --
source ~/miniconda3/bin/activate
conda activate dcredit
set -u
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd ~/dynamic-credit

case $MODEL in
  tabicl) MODEL_FLAGS="--only_tabicl" ;;
  tabpfn) MODEL_FLAGS="--only_tabpfn --tabpfn_version v3" ;;
  *) echo "modelo invalido: $MODEL"; exit 1 ;;
esac
SW_FLAG=""; [ "$SW" = "no_sw" ] && SW_FLAG="--no_sw"

# A pipeline cai para CPU em silencio se a GPU estiver inutilizavel; aqui isso aborta o job.
python -c "import torch; torch.zeros(1, device='cuda'); torch.cuda.synchronize()" \
  || { echo "GPU indisponivel; abortando"; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
echo "$(date '+%F %T') inicio $MODEL $SW ctx$CTX no $(hostname)"
python -u Pipelines/pipe_sa_clf.py --oot $MODEL_FLAGS $SW_FLAG \
  --context_size $CTX --tabicl_n_estimators 4
echo "$(date '+%F %T') fim $MODEL $SW ctx$CTX"
```

Envio do script:

```bash
scp run_fm.sbatch headnode:~/jobs/
```

**1a tentativa: falhou.** Os jobs 125916, 125917, 125918 e 125919 saíram com `FAILED` em menos
de 5 s, sem rodar a pipeline. O erro foi
`ArgumentError: activate does not accept more than one argument`. O `source activate` herdava
os argumentos posicionais do script. O 125919 já tinha falhado quando o `scancel` chegou.

```bash
ssh headnode 'cd ~/jobs
j1=$(sbatch --parsable --job-name=dc_tabicl_sw_100k   --time=12:00:00 run_fm.sbatch tabicl with_sw 100000)
j2=$(sbatch --parsable --job-name=dc_tabicl_nosw_100k --time=12:00:00 --dependency=afterany:$j1 run_fm.sbatch tabicl no_sw 100000)
j3=$(sbatch --parsable --job-name=dc_tabpfn_sw_100k   --time=1-00:00:00 --dependency=afterany:$j2 run_fm.sbatch tabpfn with_sw 100000)
j4=$(sbatch --parsable --job-name=dc_tabpfn_nosw_100k --time=1-00:00:00 --dependency=afterany:$j3 run_fm.sbatch tabpfn no_sw 100000)'
ssh headnode 'for j in 125916 125917 125918; do cat ~/slurm/*_$j.out ~/slurm/*_$j.err; done; sacct -j 125916,125917,125918 -o JobID%12,JobName%22,State,ExitCode,Elapsed'
ssh headnode 'scancel 125919; sacct -j 125919 -o JobID%12,State'
```

A correção foi limpar os argumentos com `set --` antes do `source` e ligar o `set -u` só depois
de ativar o conda.

**2a tentativa.** Primeiro só o job 1, conferido antes de encadear os demais:

```bash
scp run_fm.sbatch headnode:~/jobs/
ssh headnode 'cd ~/jobs; sbatch --parsable --job-name=dc_tabicl_sw_100k --time=12:00:00 run_fm.sbatch tabicl with_sw 100000'
# -> 125920
ssh headnode 'f=~/slurm/dc_tabicl_sw_100k_125920; timeout 300 bash -c "until grep -q \"\[TabICL\] contexto\" $f.out || ! squeue -h -j 125920 | grep -q .; do sleep 15; done"; head -12 $f.out; tail -8 $f.err'
# -> rodando em dl-06, 1a iteração com contexto 100,000/155,333 (64.4%), .err vazio

ssh headnode 'cd ~/jobs
j2=$(sbatch --parsable --job-name=dc_tabicl_nosw_100k --time=12:00:00 --dependency=afterany:125920 run_fm.sbatch tabicl no_sw 100000)
j3=$(sbatch --parsable --job-name=dc_tabpfn_sw_100k   --time=1-00:00:00 --dependency=afterany:$j2 run_fm.sbatch tabpfn with_sw 100000)
j4=$(sbatch --parsable --job-name=dc_tabpfn_nosw_100k --time=1-00:00:00 --dependency=afterany:$j3 run_fm.sbatch tabpfn no_sw 100000)'
# -> 125921, 125922, 125923 em PD (Dependency)
```

| Job | Nome | Limite |
|---|---|---|
| 125920 | dc_tabicl_sw_100k | 12 h |
| 125921 | dc_tabicl_nosw_100k | 12 h |
| 125922 | dc_tabpfn_sw_100k | 24 h |
| 125923 | dc_tabpfn_nosw_100k | 24 h |

Acompanhamento e cancelamento:

```bash
ssh headnode 'squeue -u lnascimento -o "%.8i %.22j %.2t %.10M %.11l %R"'
ssh headnode 'grep -c Progress: ~/slurm/dc_tabicl_sw_100k_125920.out'   # de 36 (18 iterações x 2 estratégias)
ssh headnode 'tail -5 ~/slurm/dc_tabicl_sw_100k_125920.err'
ssh headnode 'scancel 125920 125921 125922 125923'                       # cancela a fila inteira
```

Os resultados ficam em `~/dynamic-credit/Postprocess/final_run_out/OOT/{TabICL,TabPFN-v3}/ts{2,4}/{with_sw,no_sw}/ctx100000/`.
Para trazer de volta:

```bash
rsync -az headnode:~/dynamic-credit/Postprocess/final_run_out/OOT/ Postprocess/final_run_out/OOT/ --include='*/' --include='*_output.json' --exclude='*'
```

### 8. Verificação de progresso (2026-11-03 21:44)

```bash
ssh headnode 'squeue -u $USER -o "%.8i %.22j %.2t %.10M %.11l %R"; sacct -j 125920,125921,125922,125923 -X -o JobID%8,JobName%22,State,ExitCode,Elapsed,Start; for f in ~/slurm/dc_*_1259{20,21,22,23}.out; do grep -c Progress: $f; grep -E "Progress:|Elapsed time" $f | tail -3; grep -v "^\s*$" ${f%.out}.err | tail -3; done; find ~/dynamic-credit/Postprocess/final_run_out -name "*_output.json"'
ssh headnode 'grep -v "^\s*$" ~/slurm/dc_tabicl_sw_100k_125920.err | grep -v "warnings.warn" | sort | uniq -c; srun --jobid=125920 --overlap nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'
```

O 125920 estava rodando havia 57 min, na iteração 8 de 18 da primeira estratégia
(Test_date 2015-06-01). Nenhum `_output.json` gravado ainda. A GPU estava em 100% de uso, com
7,3 GB de 24 GB. O `.err` só tinha 9 ocorrências do `UserWarning` de categorias desconhecidas
do sklearn, o mesmo aviso que aparece 34 vezes no log local de 30k. Os demais jobs estavam em
PD (Dependency).

### 9. Verificação de progresso (2026-11-04 09:12)

```bash
ssh headnode 'squeue -u $USER; sacct -j 125920,125921,125922,125923 -X -o JobID%8,JobName%22,State,ExitCode,Elapsed,Start,End; for f in ~/slurm/dc_*_1259{20,21,22,23}.out; do grep -c Progress: $f; grep -E "Progress:|Elapsed time|inicio|fim " $f | tail -3; grep -v "^\s*$" ${f%.out}.err | grep -v "warnings.warn\|unknown categories" | tail -5; done; find ~/dynamic-credit/Postprocess/final_run_out -name "*_output.json"'
```

| Job | Estado | Duração |
|---|---|---|
| 125920 TabICL with_sw | COMPLETED, exit 0 | 3h55 |
| 125921 TabICL no_sw | COMPLETED, exit 0 | 3h59 |
| 125922 TabPFN-v3 with_sw | RUNNING, 16 de 36 | 4h31 até agora |
| 125923 TabPFN-v3 no_sw | PD (Dependency) | |

Fora os avisos de categoria do sklearn, os `.err` estão vazios.

Cópia dos resultados do TabICL 100k para a máquina local, só os `*_output.json` (os caminhos
`ctx100000` não existiam localmente, então nada foi sobrescrito):

```bash
rsync -az --include='*/' --include='*_output.json' --exclude='*' --prune-empty-dirs \
  headnode:~/dynamic-credit/Postprocess/final_run_out/OOT/ Postprocess/final_run_out/OOT/
```

### 10. Verificação de progresso (2026-11-04 11:16)

```bash
ssh headnode 'squeue -u $USER; sacct -j 125922,125923 -X -o JobID%8,JobName%22,State,ExitCode,Elapsed,Start,End; for f in ~/slurm/dc_tabpfn_*_1259{22,23}.out; do grep -c Progress: $f; grep -E "Progress:|Elapsed time|inicio|fim " $f | tail -3; grep -v "^\s*$" ${f%.out}.err | grep -v "warnings.warn\|unknown categories" | tail -5; done; find ~/dynamic-credit/Postprocess/final_run_out -name "*_output.json"'
rsync -az --include='*/' --include='*_output.json' --exclude='*' --prune-empty-dirs \
  headnode:~/dynamic-credit/Postprocess/final_run_out/OOT/ Postprocess/final_run_out/OOT/
```

O 125922 (TabPFN-v3 with_sw) estava rodando havia 6h34, em 26 de 36. A estratégia ts2 já tinha
terminado e gravado o JSON, e a ts4 estava em 8 de 18. Fora os avisos de categoria, o `.err`
estava vazio. O 125923 seguia em PD. O JSON `TabPFN-v3/ts2/with_sw/ctx100000` foi trazido para a
máquina local.

### 11. Verificação de progresso (2026-11-04 19:21)

```bash
ssh headnode 'squeue -u $USER; sacct -j 125922,125923 -X -o JobID%8,JobName%22,State,ExitCode,Elapsed,Start,End; for f in ~/slurm/dc_tabpfn_*_1259{22,23}.out; do grep -c Progress: $f; grep -E "Progress:|Elapsed time|inicio|fim " $f | tail -3; grep -v "^\s*$" ${f%.out}.err | grep -v "warnings.warn\|unknown categories" | tail -5; done; find ~/dynamic-credit/Postprocess/final_run_out -name "*_output.json"'
rsync -az --include='*/' --include='*_output.json' --exclude='*' --prune-empty-dirs \
  headnode:~/dynamic-credit/Postprocess/final_run_out/OOT/ Postprocess/final_run_out/OOT/
```

O 125922 (TabPFN-v3 with_sw) terminou com COMPLETED, exit 0, em 8h18. O 125923 (TabPFN-v3 no_sw)
estava rodando havia 6h21, em 24 de 36, com a ts2 concluída. Fora os avisos de categoria, os
`.err` estavam vazios. Os JSONs novos foram trazidos para a máquina local.

### 12. Verificação de progresso (2026-11-04 20:01)

```bash
ssh headnode 'squeue -u $USER; sacct -j 125923 -X -o JobID%8,JobName%22,State,ExitCode,Elapsed,Start,End; f=~/slurm/dc_tabpfn_nosw_100k_125923.out; grep -c Progress: $f; grep -E "Progress:|Elapsed time|inicio|fim " $f | tail -3; grep -v "^\s*$" ${f%.out}.err | grep -v "warnings.warn\|unknown categories" | tail -5; find ~/dynamic-credit/Postprocess/final_run_out -name "*_output.json" | wc -l'
```

O 125923 (TabPFN-v3 no_sw) estava rodando havia 7h02, em 27 de 36, com a ts4 em 9 de 18. Fora
os avisos de categoria, o `.err` estava vazio. Havia 7 de 8 JSONs gravados no cluster, todos já
copiados para a máquina local. Nada foi copiado nesta verificação.

### 13. Fim da fila (verificado em 2026-11-05 13:30)

```bash
ssh headnode 'squeue -u $USER; sacct -j 125923 -X -o JobID%8,JobName%22,State,ExitCode,Elapsed,Start,End; f=~/slurm/dc_tabpfn_nosw_100k_125923.out; grep -c Progress: $f; grep -E "Progress:|Elapsed time|inicio|fim " $f | tail -3; grep -v "^\s*$" ${f%.out}.err | grep -v "warnings.warn\|unknown categories" | tail -5; find ~/dynamic-credit/Postprocess/final_run_out -name "*_output.json" | wc -l'
rsync -az --include='*/' --include='*_output.json' --exclude='*' --prune-empty-dirs \
  headnode:~/dynamic-credit/Postprocess/final_run_out/OOT/ Postprocess/final_run_out/OOT/
```

O 125923 (TabPFN-v3 no_sw) terminou em 2026-11-04 21:29 com COMPLETED, exit 0, em 8h30. Não
havia mais jobs na fila. Os 8 JSONs de `ctx100000` estão na máquina local.

| Job | Experimento | Estado | Duração |
|---|---|---|---|
| 125920 | TabICL with_sw | COMPLETED | 3h55 |
| 125921 | TabICL no_sw | COMPLETED | 3h59 |
| 125922 | TabPFN-v3 with_sw | COMPLETED | 8h18 |
| 125923 | TabPFN-v3 no_sw | COMPLETED | 8h30 |

No cluster continuam o env `dcredit`, o código, os dados, os pesos e as saídas em
`~/dynamic-credit/Postprocess/final_run_out/`, incluindo os parquets por iteração, que não foram
copiados.
