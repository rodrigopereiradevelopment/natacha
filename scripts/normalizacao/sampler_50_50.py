#!/usr/bin/env python3
"""Sampler 50/50 para balancear diálogo e narrativa no treino.

Lê treino.txt (já separado por holdout), conta linhas de cada modo,
e reamostras para 50% diálogo / 50% narrativa.
Usa seed fixa para reprodutibilidade.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

TREINO = Path("dados/embeddings/holdout/fase6/treino.txt")
SAIDA = Path("dados/embeddings/holdout/fase6/treino_50_50.txt")
SEED = 42


def modo_linha(linha: str) -> str:
    """Retorna 'dialogo' ou 'narrativa' baseado no primeiro caractere não-espaço."""
    s = linha.lstrip()
    if not s:
        return "vazio"
    return "dialogo" if s[0] in "—–-\"" else "narrativa"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--entrada", type=Path, default=TREINO)
    parser.add_argument("--saida", type=Path, default=SAIDA)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Lê e classifica
    dialogo = []
    narrativa = []
    with open(args.entrada, "r", encoding="utf-8") as f:
        for linha in f:
            if not linha.strip():
                continue
            m = modo_linha(linha)
            if m == "dialogo":
                dialogo.append(linha.rstrip("\n"))
            elif m == "narrativa":
                narrativa.append(linha.rstrip("\n"))

    print(f"Original: diálogo={len(dialogo)} narrativa={len(narrativa)} total={len(dialogo)+len(narrativa)}")

    # Balanceia para 50/50
    alvo = min(len(dialogo), len(narrativa))
    dialogo_sel = rng.sample(dialogo, alvo) if len(dialogo) > alvo else dialogo
    narrativa_sel = rng.sample(narrativa, alvo) if len(narrativa) > alvo else narrativa

    # Intercala aleatoriamente
    combinado = dialogo_sel + narrativa_sel
    rng.shuffle(combinado)

    with open(args.saida, "w", encoding="utf-8") as f:
        for linha in combinado:
            f.write(linha + "\n\n")

    print(f"Saída: diálogo={len(dialogo_sel)} narrativa={len(narrativa_sel)} total={len(combinado)}")
    print(f"Arquivo salvo em: {args.saida}")


if __name__ == "__main__":
    main()