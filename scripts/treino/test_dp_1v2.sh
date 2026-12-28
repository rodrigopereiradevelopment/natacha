#!/usr/bin/env bash
# ============================================================================
# test_dp_1v2.sh -- teste comparativo do treino data parallel (Tarefa 2)
#
# Valida no Kaggle (2 GPUs):
#   1. treino curto do mesmo estado inicial com --gpus 1 vs --gpus 2:
#      contadores (gtok/pos_global/step) iguais, pesos dentro da tolerancia
#      float32, estado.json com gpus=1/2, log de all-reduce (caminho + tempo);
#   2. retomada do mesmo checkpoint/estado salvo com 2 GPUs usando --gpus 2
#      e --gpus 1: contadores iguais, pesos dentro da tolerancia e aviso de
#      mudanca de GPUs visivel no log/estado.
#
# Variaveis opcionais:
#   ROOT/PRETOK_DIR/VOCAB/OUT_DIR/BIN/CUDA_ARCH como em kaggle_piloto_250m.sh
#   MAX_TOKENS (default 200000), TOL_ABS (1e-5), TOL_REL (1e-5)
#   TOL_LOSS (5e-3; o log imprime loss com 4 algarismos significativos)
#   DIM/LAYERS/FF/MAX_SEQ/BATCH/LR (defaults: config de produção 512d/8L)
#
# Uso:
#   PRETOK_DIR=/kaggle/input/natacha-pretok-16k \
#       bash scripts/treino/test_dp_1v2.sh
#   # smoke mais curto (config pequena):
#   PRETOK_DIR=... DIM=64 LAYERS=2 FF=256 MAX_TOKENS=50000 \
#       bash scripts/treino/test_dp_1v2.sh
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PRETOK_DIR="${PRETOK_DIR:-$ROOT/dados/pretok_16k}"
VOCAB="${VOCAB:-$ROOT/dados/embeddings/bpe_16k/vocab_16k.json}"
OUT_DIR="${OUT_DIR:-/kaggle/working/test_dp_1v2}"
BIN="${BIN:-/kaggle/working/main_train_cuda_v2_dp}"
CUDA_ARCH="${CUDA_ARCH:-sm_75}"
MAX_TOKENS="${MAX_TOKENS:-200000}"
TOL_ABS="${TOL_ABS:-1e-5}"
TOL_REL="${TOL_REL:-1e-5}"
TOL_LOSS="${TOL_LOSS:-5e-3}"
DIM="${DIM:-512}"
LAYERS="${LAYERS:-8}"
FF="${FF:-2048}"
MAX_SEQ="${MAX_SEQ:-512}"
BATCH="${BATCH:-8}"
LR="${LR:-3e-4}"

log() { printf '\n[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

for f in "$PRETOK_DIR/shards_manifest.json" "$VOCAB" \
         "$ROOT/src/treino/main_train_cuda_v2.cu"; do
    [[ -e "$f" ]] || { echo "ERRO: nao encontrei $f" >&2; exit 1; }
done
if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERRO: nvcc nao encontrado; rode na GPU (Kaggle)." >&2
    exit 1
fi
if [[ -z "${BIN:-}" || ! -x "$BIN" ]]; then
    log "compilando com nvcc (arch=$CUDA_ARCH)"
    nvcc -std=c++17 -O3 -arch="$CUDA_ARCH" \
        -I"$ROOT/src/embeddings" -I"$ROOT/src/attention_eigen" \
        -I"$ROOT/src/treino" -I/usr/include/eigen3 \
        "$ROOT/src/treino/main_train_cuda_v2.cu" \
        "$ROOT/src/attention_eigen/attention_eigen.cpp" \
        -o "$BIN" -lpthread -lcublas -lcudart
fi
mkdir -p "$OUT_DIR"

COMUM=(
    --pretok "$PRETOK_DIR"
    --vocab "$VOCAB"
    --dim "$DIM" --layers "$LAYERS" --ff "$FF" --max-seq "$MAX_SEQ" --heads 1
    --epochs 1 --batch "$BATCH" --lr "$LR" --seed 42
)

check_state() {
    # $1=estado A, $2=estado B, $3=gpus esperado A, $4=gpus esperado B,
    # $5=rotulo
    python3 - "$1" "$2" "$3" "$4" "$5" <<'PY'
import json, sys
pa, pb, ga, gb, label = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
with open(pa) as f: a = json.load(f)
with open(pb) as f: b = json.load(f)
if a.get("gpus") != ga or b.get("gpus") != gb:
    raise SystemExit(f"ERRO [{label}]: gpus no estado A/B = {a.get('gpus')}/{b.get('gpus')} (esperado {ga}/{gb})")
for k in ("gtok", "pos_global", "step", "epoca", "max_seq", "seed"):
    if a.get(k) != b.get(k):
        raise SystemExit(f"ERRO [{label}]: contador {k} difere: {a.get(k)} vs {b.get(k)}")
print(f"[{label}] estado OK: gtok={a['gtok']} pos_global={a['pos_global']} step={a['step']} gpus={a['gpus']}/{b['gpus']}")
PY
}

check_loss_log() {
    # $1=log A, $2=log B, $3=rotulo; compara as linhas "Epoch N loss=..."
    python3 - "$1" "$2" "$3" "$TOL_LOSS" <<'PYLOSS'
import math, re, sys
pa, pb, label, tol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
def losses(path):
    with open(path, errors="replace") as f:
        txt = f.read()
    return [float(m.group(2)) for m in re.finditer(
        r"^Epoch (\d+) loss=([-+0-9.eE]+)", txt, re.M)]
la, lb = losses(pa), losses(pb)
if not la or not lb:
    raise SystemExit(f"ERRO [{label}]: log sem linha Epoch ... loss=...")
if len(la) != len(lb):
    raise SystemExit(f"ERRO [{label}]: numero de epocas difere ({len(la)} vs {len(lb)})")
vals = list(zip(la, lb))
if not all(math.isfinite(x) and math.isfinite(y) for x, y in vals):
    raise SystemExit(f"ERRO [{label}]: loss nao finita no log")
worst = max(abs(x - y) for x, y in vals)
if worst > tol:
    raise SystemExit(f"ERRO [{label}]: loss difere {worst:.6g} > tol {tol:.3g} ({la} vs {lb})")
print(f"[{label}] loss OK: {la} vs {lb} (max_diff={worst:.6g}, tol={tol:.3g})")
PYLOSS
}

log "== 1) treino inicial 1 GPU vs 2 GPUs (max_tokens=$MAX_TOKENS) =="
"$BIN" "${COMUM[@]}" --gpus 1 --max-tokens "$MAX_TOKENS" \
    --save-pesos "$OUT_DIR/fresh_1gpu.bin" 2>&1 | tee "$OUT_DIR/fresh_1gpu.log"
"$BIN" "${COMUM[@]}" --gpus 2 --max-tokens "$MAX_TOKENS" \
    --save-pesos "$OUT_DIR/fresh_2gpu.bin" 2>&1 | tee "$OUT_DIR/fresh_2gpu.log"

grep -q "\[dp\] all-reduce de gradientes:" "$OUT_DIR/fresh_2gpu.log" \
    || { echo "ERRO: log 2 GPUs sem caminho do all-reduce" >&2; exit 1; }
grep -q "\[dp\] step=.*all-reduce=.*ms" "$OUT_DIR/fresh_2gpu.log" \
    || { echo "ERRO: log 2 GPUs sem tempo de all-reduce por passo" >&2; exit 1; }
grep -q "\[dp\] all-reduce total:" "$OUT_DIR/fresh_2gpu.log" \
    || { echo "ERRO: log 2 GPUs sem resumo do all-reduce" >&2; exit 1; }
if grep -q "\[dp\]" "$OUT_DIR/fresh_1gpu.log"; then
    echo "ERRO: log 1 GPU contem linhas [dp] (modo padrao foi alterado)" >&2
    exit 1
fi

check_state "$OUT_DIR/fresh_1gpu.bin.state.json" \
            "$OUT_DIR/fresh_2gpu.bin.state.json" 1 2 "fresh"
python3 "$ROOT/scripts/treino/comparar_natc.py" \
    "$OUT_DIR/fresh_1gpu.bin" "$OUT_DIR/fresh_2gpu.bin" \
    --tol-abs "$TOL_ABS" --tol-rel "$TOL_REL"
check_loss_log "$OUT_DIR/fresh_1gpu.log" "$OUT_DIR/fresh_2gpu.log" "fresh"

log "== 2) retomada do mesmo estado salvo em 2 GPUs: --gpus 1 vs --gpus 2 =="
MID_TOKENS=$((MAX_TOKENS / 2))
[[ "$MID_TOKENS" -ge 1 ]] || { echo "ERRO: MAX_TOKENS pequeno demais" >&2; exit 1; }
"$BIN" "${COMUM[@]}" --gpus 2 --max-tokens "$MID_TOKENS" \
    --save-pesos "$OUT_DIR/mid_2gpu.bin" 2>&1 | tee "$OUT_DIR/mid_2gpu.log"
MID_STATE="$OUT_DIR/mid_2gpu.bin.state.json"
[[ -f "$MID_STATE" ]] || { echo "ERRO: estado intermediario ausente: $MID_STATE" >&2; exit 1; }
# O treinador grava o estado de retomada no mesmo caminho de --state; cada
# retomada recebe uma copia para partir do mesmo ponto sem sobrescrever o outro.
STATE_2GPU="$OUT_DIR/resume_2gpu.state.json"
STATE_1GPU="$OUT_DIR/resume_1gpu.state.json"
cp "$MID_STATE" "$STATE_2GPU"
cp "$MID_STATE" "$STATE_1GPU"

"$BIN" "${COMUM[@]}" --gpus 2 --retomar --state "$STATE_2GPU" \
    --max-tokens "$MAX_TOKENS" --save-pesos "$OUT_DIR/resume_2gpu.bin" \
    2>&1 | tee "$OUT_DIR/resume_2gpu.log"
"$BIN" "${COMUM[@]}" --gpus 1 --retomar --state "$STATE_1GPU" \
    --max-tokens "$MAX_TOKENS" --save-pesos "$OUT_DIR/resume_1gpu.bin" \
    2>&1 | tee "$OUT_DIR/resume_1gpu.log"

grep -q "AVISO: estado salvo com 2 GPU(s); treino atual com 1 GPU(s)" \
    "$OUT_DIR/resume_1gpu.log" \
    || { echo "ERRO: aviso de retomada 2->1 GPU ausente no log" >&2; exit 1; }

check_state "$STATE_1GPU" "$STATE_2GPU" 1 2 "resume"
python3 "$ROOT/scripts/treino/comparar_natc.py" \
    "$OUT_DIR/resume_1gpu.bin" "$OUT_DIR/resume_2gpu.bin" \
    --tol-abs "$TOL_ABS" --tol-rel "$TOL_REL"
check_loss_log "$OUT_DIR/resume_1gpu.log" "$OUT_DIR/resume_2gpu.log" "resume"

log "TODOS OS TESTES DP 1 vs 2 GPUs PASSARAM"
