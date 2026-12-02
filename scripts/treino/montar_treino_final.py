#!/usr/bin/env python3
# scripts/treino/montar_treino_final.py
# Monta o arquivo de treino final misturando GigaVerbo limpo + Lore da Natacha.
#
# O GigaVerbo é lido em streaming e cortado em blocos de parágrafo:
# cada linha não vazia é um parágrafo; linhas maiores que
# --max-palavras-por-bloco são divididas. O limite --max-gigaverbo-tokens
# conta palavras e funciona mesmo em arquivos sem linhas vazias (caso do
# gigaverbo_50M_limpo.txt).
#
# Uso:
#   python3 scripts/treino/montar_treino_final.py \
#       --gigaverbo dados/embeddings/limpo/gigaverbo_50M_limpo.txt \
#       --lore-dir dados/embeddings/aprovado/fase6 \
#       --saida dados/embeddings/treino_final.txt \
#       --max-gigaverbo-tokens 5000000

from __future__ import annotations

import argparse
import random
from pathlib import Path


def ler_arquivo(caminho: Path) -> str:
    with open(caminho, "r", encoding="utf-8") as f:
        return f.read()


def contar_palavras(texto: str) -> int:
    return len(texto.split())


def carregar_gigaverbo(
    caminho: Path,
    max_palavras: int,
    max_palavras_por_bloco: int,
) -> tuple[list[str], int]:
    """Lê o GigaVerbo em streaming e corta em blocos de parágrafo.

    Cada linha não vazia é tratada como um parágrafo (o GigaVerbo limpo tem
    um documento/comentário por linha e nenhuma linha vazia). Linhas maiores
    que ``max_palavras_por_bloco`` são divididas em blocos desse tamanho.

    O orçamento ``max_palavras`` é global: o último bloco pode ser truncado
    para não ultrapassar o limite. Retorna ``(blocos, palavras_usadas)``.
    """
    blocos: list[str] = []
    total = 0

    with open(caminho, "r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue

            palavras = linha.split()
            for inicio in range(0, len(palavras), max_palavras_por_bloco):
                if total >= max_palavras:
                    return blocos, total

                trecho = palavras[inicio:inicio + max_palavras_por_bloco]
                restante = max_palavras - total
                if len(trecho) > restante:
                    trecho = trecho[:restante]

                blocos.append(" ".join(trecho))
                total += len(trecho)

                if total >= max_palavras:
                    return blocos, total

    return blocos, total


def main() -> None:
    ap = argparse.ArgumentParser(description="Monta arquivo de treino final (GigaVerbo + Lore).")
    ap.add_argument("--gigaverbo", type=Path, required=True,
                    help="Arquivo GigaVerbo limpo (50M tokens)")
    ap.add_argument("--lore-dir", type=Path, required=True,
                    help="Diretório com arquivos de Lore da Natacha")
    ap.add_argument("--saida", type=Path, required=True,
                    help="Arquivo de saída do treino final")
    ap.add_argument("--max-gigaverbo-tokens", type=int, default=1_000_000,
                    help="Máximo de palavras do GigaVerbo (proxy de tokens; padrao: 1M)")
    ap.add_argument("--max-palavras-por-bloco", type=int, default=128,
                    help="Máximo de palavras por bloco de parágrafo (padrao: 128)")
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

    # --- Carrega GigaVerbo (streaming, em blocos de parágrafo) ---
    print(f"Lendo GigaVerbo (limite {args.max_gigaverbo_tokens:,} palavras, "
          f"blocos de até {args.max_palavras_por_bloco} palavras)...")
    gv_blocos, gv_palavras = carregar_gigaverbo(
        args.gigaverbo,
        args.max_gigaverbo_tokens,
        args.max_palavras_por_bloco,
    )
    print(f"GigaVerbo: {len(gv_blocos):,} blocos, {gv_palavras:,} palavras "
          f"(limite {args.max_gigaverbo_tokens:,})")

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
