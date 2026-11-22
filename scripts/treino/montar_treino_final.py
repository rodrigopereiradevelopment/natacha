#!/usr/bin/env python3
# scripts/treino/montar_treino_final.py
# Monta o arquivo de treino final misturando GigaVerbo limpo + Lore da Natacha.
# Uso:
#   python3 scripts/treino/montar_treino_final.py \
#       --gigaverbo dados/embeddings/limpo/gigaverbo_50M_limpo.txt \
#       --lore-dir dados/embeddings/limpo/fase6 \
#       --saida dados/embeddings/treino_final.txt \
#       --max-gigaverbo-tokens 1000000

from __future__ import annotations

import argparse
import random
from pathlib import Path


def ler_arquivo(caminho: Path) -> str:
    with open(caminho, "r", encoding="utf-8") as f:
        return f.read()


def contar_palavras(texto: str) -> int:
    return len(texto.split())


def main() -> None:
    ap = argparse.ArgumentParser(description="Monta arquivo de treino final (GigaVerbo + Lore).")
    ap.add_argument("--gigaverbo", type=Path, required=True,
                    help="Arquivo GigaVerbo limpo (50M tokens)")
    ap.add_argument("--lore-dir", type=Path, required=True,
                    help="Diretório com arquivos de Lore da Natacha")
    ap.add_argument("--saida", type=Path, required=True,
                    help="Arquivo de saída do treino final")
    ap.add_argument("--max-gigaverbo-tokens", type=int, default=1_000_000,
                    help="Máximo de tokens do GigaVerbo (padrao: 1M para treino rapido)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # --- Carrega Lore ---
    lore_files = sorted(args.lore_dir.glob("*.txt"))
    if not lore_files:
        print(f"Erro: nenhum arquivo .txt encontrado em {args.lore_dir}")
        return

    lore_textos = []
    for f in lore_files:
        texto = ler_arquivo(f).strip()
        if texto:
            lore_textos.append(texto)

    lore_total = " ".join(lore_textos)
    lore_palavras = contar_palavras(lore_total)
    print(f"Lore: {len(lore_files)} arquivos, {lore_palavras:,} palavras")

    # --- Carrega GigaVerbo (streaming para não travar RAM) ---
    print(f"Lendo GigaVerbo (limite {args.max_gigaverbo_tokens:,} tokens)...")
    gv_palavras = 0
    gv_blocos = []
    bloco_atual = []

    with open(args.gigaverbo, "r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                if bloco_atual:
                    gv_blocos.append(" ".join(bloco_atual))
                    gv_palavras += len(bloco_atual)
                    bloco_atual = []
                if gv_palavras >= args.max_gigaverbo_tokens:
                    break
            else:
                bloco_atual.extend(linha.split())

        if bloco_atual and gv_palavras < args.max_gigaverbo_tokens:
            gv_blocos.append(" ".join(bloco_atual))
            gv_palavras += len(bloco_atual)

    gv_total = "\n\n".join(gv_blocos)
    print(f"GigaVerbo: {len(gv_blocos)} blocos, {gv_palavras:,} palavras (limite {args.max_gigaverbo_tokens:,})")

    # --- Mistura: embaralha blocos de ambos ---
    todos_blocos = gv_blocos + lore_textos
    rng.shuffle(todos_blocos)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.saida, "w", encoding="utf-8") as f:
        for bloco in todos_blocos:
            f.write(bloco + "\n\n")

    total_palavras = contar_palavras(" ".join(todos_blocos))
    print(f"\n=== Treino final montado ===")
    print(f"Saída: {args.saida}")
    print(f"Total de blocos: {len(todos_blocos):,}")
    print(f"Total de palavras: {total_palavras:,}")
    print(f"  - GigaVerbo: {gv_palavras:,} ({gv_palavras/total_palavras*100:.1f}%)")
    print(f"  - Lore: {lore_palavras:,} ({lore_palavras/total_palavras*100:.1f}%)")


if __name__ == "__main__":
    main()
