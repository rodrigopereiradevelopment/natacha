#!/usr/bin/env bash
# scripts/dados/orquestrar_limpeza_5b.sh
# Espera o download (PID 739734) terminar e então limpa cada parte_XX.txt,
# uma por vez, gerando parte_XX_limpa.txt em dados/corpus_5b_limpo/.
#
# Regras:
#  - não começa antes do download terminar;
#  - uma parte por processo Python (RAM liberada entre partes);
#  - se a RAM disponível estiver baixa, espera 30 s antes da próxima;
#  - se uma parte falhar, registra no log e NÃO reinicia sozinho;
#  - não sobrescreve saída existente (pula e registra).
set -u

PID_DOWNLOAD="${PID_DOWNLOAD:-739734}"
ENTRADA_DIR="dados/corpus_5b"
SAIDA_DIR="dados/corpus_5b_limpo"
LIMPAR="scripts/dados/limpar_boilerplate_5b.py"
LOG="$SAIDA_DIR/limpeza_automatica.log"
RAM_MIN_MB=1024

mkdir -p "$SAIDA_DIR"
: > "$LOG"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"
}

log "orquestrador iniciado (PID $$)"
log "aguardando download PID $PID_DOWNLOAD terminar..."

while kill -0 "$PID_DOWNLOAD" 2>/dev/null; do
    sleep 15
done

log "download PID $PID_DOWNLOAD encerrado. iniciando limpeza."

shopt -s nullglob
partes=("$ENTRADA_DIR"/parte_*.txt)
if [ ${#partes[@]} -eq 0 ]; then
    log "ERRO: nenhum $ENTRADA_DIR/parte_*.txt encontrado."
    exit 1
fi

log "partes encontradas: ${#partes[@]}"

for entrada in "${partes[@]}"; do
    nome="$(basename "$entrada" .txt)"
    saida="$SAIDA_DIR/${nome}_limpa.txt"

    if [ -e "$saida" ]; then
        log "PULANDO $nome: saída já existe ($saida). Não reinicio automaticamente."
        continue
    fi

    # Espera RAM se estiver apertada (máx. 20 tentativas = 10 min).
    tent=0
    while :; do
        ram_avail=$(free -m | awk '/^Mem:/ {print $7}')
        if [ -z "$ram_avail" ]; then
            ram_avail=999999
        fi
        if [ "$ram_avail" -ge "$RAM_MIN_MB" ]; then
            break
        fi
        tent=$((tent + 1))
        if [ "$tent" -gt 20 ]; then
            log "AVISO: RAM disponível ${ram_avail}MB após 10 min; seguindo mesmo assim."
            break
        fi
        log "RAM disponível ${ram_avail}MB < ${RAM_MIN_MB}MB; aguardando 30s (tentativa $tent/20)."
        sleep 30
    done

    log "INICIANDO $nome (RAM disponível: ${ram_avail}MB)"
    inicio=$(date +%s)
    python3 "$LIMPAR" --arquivo "$entrada" --saida-dir "$SAIDA_DIR" >> "$LOG" 2>&1
    rc=$?
    fim=$(date +%s)
    dur=$((fim - inicio))

    if [ "$rc" -eq 0 ] && [ -e "$saida" ]; then
        linhas=$(wc -l < "$saida")
        palavras=$(wc -w < "$saida")
        log "OK $nome: $linhas linhas, $palavras palavras, ${dur}s"
    else
        log "ERRO $nome: limpeza retornou código $rc após ${dur}s. Não reinicio automaticamente."
    fi

    # Libera RAM entre partes: o processo Python já saiu; dá tempo ao SO.
    sleep 5
done

log "limpeza concluída (ou interrompida). arquivos em $SAIDA_DIR:"
ls -1sh "$SAIDA_DIR"/parte_*_limpa.txt 2>/dev/null | tee -a "$LOG" || true
