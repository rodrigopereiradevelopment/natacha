#!/usr/bin/env bash
# ============================================================================
# kaggle_piloto_250m.sh -- piloto de 250M tokens no Kaggle (GPU T4/P100)
#
# Fluxo:
#   1. compila o trainer CUDA (nvcc + cuBLAS);
#   2. roda APENAS os gates de paridade P2-P9 (aborta se algo divergir);
#   3. treina com checkpoint a cada 10M e rotacao (mantem os 3 ultimos .bin
#      de ~335 MB), em 1 GPU (GPUS=1, default) ou 2 GPUs (GPUS=2, data parallel);
#   4. se HF_REPO estiver definido, sobe os marcos atingidos para o Hugging
#      Face em paralelo (hook em loop) e faz uma varredura final ao terminar.
#
# Retomada: se $STATE (default $OUT_DIR/estado.json) existir, roda com --retomar
# (a nao ser que RETOMAR=0). Os shards pretokenizados vao como Kaggle Dataset
# (uint16, 2.9 GB); monte-o em /kaggle/input e aponte PRETOK_DIR para a pasta.
#
# Variaveis (todas opcionais, com defaults):
#   ROOT          raiz do repo (default: deduzido deste script)
#   PRETOK_DIR    pasta com shards_manifest.json + shard_*.tok/.idx
#   VOCAB         vocab_16k.json
#   OUT_DIR       checkpoints (default: /kaggle/working/natacha_ckpts)
#   STATE         estado de retomada (default: $OUT_DIR/estado.json)
#   BIN           binario compilado
#   CUDA_ARCH     sm_75 (T4) | sm_60 (P100)
#   GPUS          1 (default) | 2 (data parallel)
#   MAX_TOKENS    250000000
#   SAVE_EVERY    10000000
#   KEEP          3
#   BATCH         8
#   LR            3e-4
#   SEED          42
#   RETOMAR       1
#   HF_REPO       usuario/natacha-16k (vazio = nao sobe)
#   HF_TOKEN      token do Hugging Face (via env; nunca por argumento)
#   MARCOS_HF     270000000,280000000,290000000,300000000,325000000,350000000,375000000,400000000
#
# Uso:
#   PRETOK_DIR=/kaggle/input/natacha-pretok-16k \
#   HF_REPO=usuario/natacha-16k HF_TOKEN=hf_... \
#       bash scripts/treino/kaggle_piloto_250m.sh
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PRETOK_DIR="${PRETOK_DIR:-$ROOT/dados/pretok_16k}"
VOCAB="${VOCAB:-$ROOT/dados/embeddings/bpe_16k/vocab_16k.json}"
OUT_DIR="${OUT_DIR:-/kaggle/working/natacha_ckpts}"
STATE="${STATE:-$OUT_DIR/estado.json}"
BIN="${BIN:-/kaggle/working/main_train_cuda_v2}"
CUDA_ARCH="${CUDA_ARCH:-sm_75}"
GPUS="${GPUS:-1}"
MAX_TOKENS="${MAX_TOKENS:-250000000}"
SAVE_EVERY="${SAVE_EVERY:-10000000}"
KEEP="${KEEP:-3}"
BATCH="${BATCH:-8}"
LR="${LR:-3e-4}"
SEED="${SEED:-42}"
RETOMAR="${RETOMAR:-1}"
HF_REPO="${HF_REPO:-}"
MARCOS_HF="${MARCOS_HF:-270000000,280000000,290000000,300000000,325000000,350000000,375000000,400000000}"

log() { printf '\n[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

if [[ "$GPUS" != "1" && "$GPUS" != "2" ]]; then
    echo "ERRO: GPUS deve ser 1 ou 2 (recebido: $GPUS)." >&2
    exit 2
fi

log "repo: $ROOT"
log "pretok: $PRETOK_DIR"
log "vocab:  $VOCAB"
log "saida:  $OUT_DIR"
log "estado: $STATE"
log "gpus:   $GPUS"

for f in "$PRETOK_DIR/shards_manifest.json" "$VOCAB" \
         "$ROOT/src/treino/main_train_cuda_v2.cu"; do
    [[ -e "$f" ]] || { echo "ERRO: nao encontrei $f" >&2; exit 1; }
done

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERRO: nvcc nao encontrado; este script roda na GPU (Kaggle)." >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "AVISO: nvidia-smi nao encontrado." >&2
else
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/treino_$(date -u +%Y%m%d_%H%M%S).log"
log "log: $LOG"

# ---------------------------------------------------------------------------
# 1) build CUDA
# ---------------------------------------------------------------------------
log "compilando com nvcc (arch=$CUDA_ARCH)"
nvcc -std=c++17 -O3 -arch="$CUDA_ARCH" \
    -I"$ROOT/src/embeddings" -I"$ROOT/src/attention_eigen" \
    -I"$ROOT/src/treino" -I/usr/include/eigen3 \
    "$ROOT/src/treino/main_train_cuda_v2.cu" \
    "$ROOT/src/attention_eigen/attention_eigen.cpp" \
    -o "$BIN" -lpthread -lcublas -lcudart
log "binario: $BIN"

# Configuracao unica para gates e treino (512d/8L/ff2048/seq512/16k).
COMUM=(
    --pretok "$PRETOK_DIR"
    --vocab "$VOCAB"
    --dim 512 --layers 8 --ff 2048 --max-seq 512 --heads 1
    --gpus "$GPUS"
    --batch "$BATCH" --lr "$LR" --epochs 1 --seed "$SEED"
)

# ---------------------------------------------------------------------------
# 2) gates P2-P9 (GPU vs Eigen): aborta antes de treinar se divergir
# ---------------------------------------------------------------------------
log "rodando gates P2-P9 (--gates-only)"
if ! "$BIN" "${COMUM[@]}" --gates-only 2>&1 | tee -a "$LOG"; then
    echo "ERRO: gates P2-P9 falharam; piloto cancelado." >&2
    exit 1
fi
log "gates OK"

# ---------------------------------------------------------------------------
# 3) hook de upload dos marcos (opcional, em paralelo)
# ---------------------------------------------------------------------------
HF_PID=""
HF_ATIVO=0
encerrar_hf() {
    local rc=$?
    trap - EXIT
    if [[ -n "$HF_PID" ]]; then
        kill "$HF_PID" 2>/dev/null || true
        wait "$HF_PID" 2>/dev/null || true
        HF_PID=""
    fi
    if [[ "$HF_ATIVO" == "1" ]]; then
        log "varredura final dos marcos HF (somente marcos atingidos)"
        python3 "$ROOT/scripts/treino/subir_marcos_hf.py" \
            --save-dir "$OUT_DIR" --repo-id "$HF_REPO" \
            --marcos "$MARCOS_HF" --private \
            >>"$LOG" 2>&1 || \
            echo "AVISO: varredura final de upload HF falhou (veja $LOG)." >&2
    fi
    exit "$rc"
}
if [[ -n "$HF_REPO" ]]; then
    if [[ -z "${HF_TOKEN:-}" ]]; then
        echo "AVISO: HF_REPO definido sem HF_TOKEN; upload desativado." >&2
    else
        HF_ATIVO=1
        trap encerrar_hf EXIT
        log "upload HF em loop: $HF_REPO (marcos $MARCOS_HF)"
        python3 "$ROOT/scripts/treino/subir_marcos_hf.py" \
            --save-dir "$OUT_DIR" --repo-id "$HF_REPO" \
            --marcos "$MARCOS_HF" --private --loop 300 \
            >>"$LOG" 2>&1 &
        HF_PID=$!
    fi
fi

# ---------------------------------------------------------------------------
# 4) piloto de 250M tokens
# ---------------------------------------------------------------------------
EXTRA=(--state "$STATE")
if [[ "$RETOMAR" == "1" && -f "$STATE" ]]; then
    log "estado encontrado; retomando ($STATE)"
    EXTRA+=(--retomar)
else
    log "sem estado anterior; iniciando do zero"
fi

log "piloto: gpus=$GPUS max_tokens=$MAX_TOKENS save_every=$SAVE_EVERY keep=$KEEP"
"$BIN" "${COMUM[@]}" \
    --max-tokens "$MAX_TOKENS" \
    --save-dir "$OUT_DIR" \
    --save-every "$SAVE_EVERY" --keep "$KEEP" \
    --save-pesos "$OUT_DIR/final.bin" \
    "${EXTRA[@]}" 2>&1 | tee -a "$LOG"

log "fim. checkpoints em $OUT_DIR:"
ls -lh "$OUT_DIR"/ckpt_tok*.bin 2>/dev/null || true
log "para continuar de onde parou, rode de novo (RETOMAR=1)."
