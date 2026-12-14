#!/usr/bin/env python3
# scripts/dados/extrair_madras1.py
# Extrai texto de Madras1/corpus-ptbr-v1 em streaming, salvando em blocos
# de N palavras (default 500M) na pasta dados/corpus_5b/.
#
# Uso:
#   python3 scripts/dados/extrair_madras1.py --limite 1000000 \
#       --out dados/corpus_5b/teste_fumaca --prefixo parte_teste
#
#   python3 scripts/dados/extrair_madras1.py            # extração completa
#
# Regras: streaming=True, sem baixar o dataset inteiro, RAM controlada
# (escrita incremental em disco), sem tocar em dados/embeddings/.

import argparse
import sys
import time
from pathlib import Path

REPO = "Madras1/corpus-ptbr-v1"
LIMITE_PADRAO = 5_000_000_000
PALAVRAS_POR_PARTE_PADRAO = 500_000_000
LOG_A_CADA = 10_000_000


def contar_palavras(texto: str) -> int:
    return len(texto.split())


def main() -> int:
    ap = argparse.ArgumentParser(description="Extrator streaming do Madras1")
    ap.add_argument("--limite", type=int, default=LIMITE_PADRAO,
                    help="total de palavras a extrair (default: 5B)")
    ap.add_argument("--palavras-por-parte", type=int, default=PALAVRAS_POR_PARTE_PADRAO,
                    help="palavras por arquivo de saída (default: 500M)")
    ap.add_argument("--out", type=Path, default=Path("dados/corpus_5b"),
                    help="pasta de saída (default: dados/corpus_5b)")
    ap.add_argument("--prefixo", default="parte",
                    help="prefixo dos arquivos (default: parte)")
    args = ap.parse_args()

    from datasets import load_dataset

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[extrair_madras1] abrindo {REPO} em streaming...", flush=True)
    ds = load_dataset(REPO, split="train", streaming=True)

    parte_idx = 1
    palavras_parte = 0
    total = 0
    ultimo_log = 0
    docs = 0
    inicio = time.time()

    parte_path = None
    fh = None  # abre a parte sob demanda (evita arquivo vazio)

    try:
        for example in ds:
            if total >= args.limite:
                break

            texto = example.get("text") or ""
            if not texto:
                continue

            w = contar_palavras(texto)
            if w == 0:
                continue

            if fh is None:
                parte_path = args.out / f"{args.prefixo}_{parte_idx:02d}.txt"
                fh = parte_path.open("w", encoding="utf-8")

            # Escrita incremental: o "buffer" é o arquivo em disco.
            fh.write(texto)
            if not texto.endswith("\n"):
                fh.write("\n")

            palavras_parte += w
            total += w
            docs += 1

            if total - ultimo_log >= LOG_A_CADA:
                ultimo_log = total
                elapsed = time.time() - inicio
                taxa = total / elapsed if elapsed > 0 else 0
                print(f"[extrair_madras1] {total:,} palavras | "
                      f"{docs:,} docs | {taxa:,.0f} palavras/s | "
                      f"parte {parte_idx} com {palavras_parte:,}", flush=True)

            if palavras_parte >= args.palavras_por_parte:
                fh.close()
                print(f"[extrair_madras1] fechado {parte_path} "
                      f"({palavras_parte:,} palavras)", flush=True)
                parte_idx += 1
                palavras_parte = 0
                fh = None
    finally:
        if fh is not None:
            fh.close()

    elapsed = time.time() - inicio
    partes_geradas = parte_idx if fh is not None else parte_idx - 1
    print(f"[extrair_madras1] concluído: {total:,} palavras em {docs:,} docs "
          f"em {elapsed:,.1f}s | partes geradas: {partes_geradas}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
