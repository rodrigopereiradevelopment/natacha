#!/usr/bin/env python3
# scripts/treino/montar_treino_final.py
# Monta o arquivo de treino final misturando GigaVerbo limpo + Lore da Natacha.
#
# Leitura 100% streaming: o GigaVerbo NUNCA e carregado inteiro na RAM.
# Cada linha nao vazia e um paragrafo; paragrafos maiores que
# --max-palavras-por-bloco sao divididos. Os blocos ficam numa janela movel de
# --janela-embaralhamento blocos, sao embaralhados e gravados direto no arquivo
# de saida (uma sequencia por linha, com "\n" simples).
#
# O Lore e intercalado na proporcao --lore-proporcao (fracao de blocos de lore
# no total). Por padrao cada bloco de lore e usado no maximo uma vez; use
# --lore-repetir para reciclar o Lore quando a proporcao exigir mais blocos.
#
# Uso:
#   python3 scripts/treino/montar_treino_final.py \
#       --gigaverbo dados/embeddings/limpo/gigaverbo_1b_limpo_final.txt \
#       --lore-dir dados/embeddings/aprovado/fase6 \
#       --saida dados/embeddings/treino_final_1b.txt \
#       --max-gigaverbo-tokens 1006112576 \
#       --lore-proporcao 0.01 \
#       --janela-embaralhamento 10000

from __future__ import annotations

import argparse
import random
from pathlib import Path


def iter_blocos_gigaverbo(
    caminho: Path,
    max_palavras_por_bloco: int,
    max_palavras: int,
):
    """Gera ``(texto, n_palavras)`` do GigaVerbo em streaming.

    O orcamento ``max_palavras`` e global e conta palavras. Use ``0`` (ou
    negativo) para nao limitar. O ultimo bloco pode ser truncado para nao
    ultrapassar o limite.
    """
    total = 0
    sem_limite = max_palavras <= 0

    with open(caminho, "r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue

            palavras = linha.split()
            for inicio in range(0, len(palavras), max_palavras_por_bloco):
                if not sem_limite and total >= max_palavras:
                    return

                trecho = palavras[inicio:inicio + max_palavras_por_bloco]
                if not sem_limite:
                    restante = max_palavras - total
                    if len(trecho) > restante:
                        trecho = trecho[:restante]

                if not trecho:
                    continue

                total += len(trecho)
                yield " ".join(trecho), len(trecho)

                if not sem_limite and total >= max_palavras:
                    return


def carregar_blocos_lore(
    lore_dir: Path,
    max_palavras_por_bloco: int,
) -> list[tuple[str, int]]:
    """Le os arquivos de Lore e devolve blocos ``(texto, n_palavras)``."""
    blocos: list[tuple[str, int]] = []
    for caminho in sorted(lore_dir.glob("*.txt")):
        with open(caminho, "r", encoding="utf-8") as f:
            for linha in f:
                linha = linha.strip()
                if not linha:
                    continue

                palavras = linha.split()
                for inicio in range(0, len(palavras), max_palavras_por_bloco):
                    trecho = palavras[inicio:inicio + max_palavras_por_bloco]
                    if trecho:
                        blocos.append((" ".join(trecho), len(trecho)))
    return blocos


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Monta arquivo de treino final (GigaVerbo + Lore) em streaming."
    )
    ap.add_argument("--gigaverbo", type=Path, required=True,
                    help="Arquivo GigaVerbo limpo (ex.: gigaverbo_1b_limpo_final.txt)")
    ap.add_argument("--lore-dir", type=Path, required=True,
                    help="Diretorio com arquivos .txt de Lore da Natacha")
    ap.add_argument("--saida", type=Path, required=True,
                    help="Arquivo de saida do treino final")
    ap.add_argument("--max-gigaverbo-tokens", type=int, default=1_000_000,
                    help="Maximo de palavras do GigaVerbo (0 = sem limite; padrao: 1M)")
    ap.add_argument("--max-palavras-por-bloco", type=int, default=128,
                    help="Maximo de palavras por bloco/paragrafo (padrao: 128)")
    ap.add_argument("--lore-proporcao", type=float, default=0.01,
                    help="Fracao alvo de blocos de Lore no total, em [0, 1) (padrao: 0.01)")
    ap.add_argument("--janela-embaralhamento", type=int, default=10_000,
                    help="Blocos por janela movel embaralhada (padrao: 10000)")
    ap.add_argument("--lore-repetir", action="store_true",
                    help="Recicla o Lore quando a proporcao exigir mais blocos do que existem")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.max_palavras_por_bloco <= 0:
        print("Erro: --max-palavras-por-bloco deve ser > 0.")
        return 2
    if args.janela_embaralhamento <= 0:
        print("Erro: --janela-embaralhamento deve ser > 0.")
        return 2
    if not (0.0 <= args.lore_proporcao < 1.0):
        print("Erro: --lore-proporcao deve estar em [0, 1).")
        return 2
    if not args.gigaverbo.is_file():
        print(f"Erro: arquivo GigaVerbo nao encontrado: {args.gigaverbo}")
        return 1
    if not args.lore_dir.is_dir():
        print(f"Erro: diretorio de Lore nao encontrado: {args.lore_dir}")
        return 1

    rng = random.Random(args.seed)

    lore_blocos = carregar_blocos_lore(
        args.lore_dir, args.max_palavras_por_bloco
    )
    lore_palavras_disponiveis = sum(n for _, n in lore_blocos)
    print(
        f"Lore: {len(lore_blocos):,} blocos, "
        f"{lore_palavras_disponiveis:,} palavras",
        flush=True,
    )

    # Blocos de Lore injetados por bloco de GigaVerbo para atingir a fracao
    # alvo: p = lore / (gv + lore)  =>  lore/gv = p / (1 - p).
    if lore_blocos and args.lore_proporcao > 0.0:
        lore_por_gv = args.lore_proporcao / (1.0 - args.lore_proporcao)
    else:
        lore_por_gv = 0.0

    janela: list[str] = []
    janela_max = args.janela_embaralhamento

    gv_blocos_n = 0
    gv_palavras = 0
    lore_blocos_n = 0
    lore_palavras = 0
    lore_idx = 0
    lore_esgotado = False
    prox_lore = 1.0

    def gravar_janela(f_out) -> None:
        rng.shuffle(janela)
        for bloco in janela:
            f_out.write(bloco + "\n")
        janela.clear()

    print(
        f"Lendo GigaVerbo (limite {args.max_gigaverbo_tokens:,} palavras, "
        f"blocos de ate {args.max_palavras_por_bloco} palavras, "
        f"janela {janela_max:,})...",
        flush=True,
    )

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.saida, "w", encoding="utf-8") as f_out:
        for bloco, n_palavras in iter_blocos_gigaverbo(
            args.gigaverbo,
            args.max_palavras_por_bloco,
            args.max_gigaverbo_tokens,
        ):
            janela.append(bloco)
            gv_blocos_n += 1
            gv_palavras += n_palavras

            # Injeta Lore proporcionalmente, sem repetir por padrao.
            if lore_blocos and lore_por_gv > 0.0 and not lore_esgotado:
                prox_lore += lore_por_gv
                while prox_lore >= 1.0:
                    if lore_idx >= len(lore_blocos):
                        if args.lore_repetir:
                            lore_idx = 0
                        else:
                            lore_esgotado = True
                            break

                    lore_bloco, lore_n = lore_blocos[lore_idx]
                    lore_idx += 1
                    janela.append(lore_bloco)
                    lore_blocos_n += 1
                    lore_palavras += lore_n
                    prox_lore -= 1.0

            if len(janela) >= janela_max:
                gravar_janela(f_out)

            if gv_blocos_n % 100_000 == 0:
                print(
                    f"  [gigaverbo] {gv_blocos_n:,} blocos | "
                    f"{gv_palavras:,} palavras | lore {lore_blocos_n:,} blocos",
                    flush=True,
                )

        gravar_janela(f_out)

    total_palavras = gv_palavras + lore_palavras
    total_blocos = gv_blocos_n + lore_blocos_n

    print("\n=== Treino final montado ===", flush=True)
    print(f"Saida: {args.saida}")
    print(f"Total de blocos: {total_blocos:,}")
    print(f"Total de palavras: {total_palavras:,}")
    if total_palavras > 0:
        print(f"  - GigaVerbo: {gv_palavras:,} "
              f"({gv_palavras / total_palavras * 100:.1f}%)")
        print(f"  - Lore: {lore_palavras:,} "
              f"({lore_palavras / total_palavras * 100:.1f}%)")
    if lore_esgotado and not args.lore_repetir:
        print("  (Lore esgotado: cada bloco foi usado uma unica vez)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
