#!/usr/bin/env python3
"""Checagem de abertura do corpus da fase 6 (13 aprovados).

Regra do manifesto (secao 2.1):
- linha nao vazia;
- dialogo estrito: linha comeca com --, -, ou " depois de espacos;
- abertura: primeira palavra, sem marcador de fala, em minusculas.

Le os 12 arquivos de dados/embeddings/acentuado/fase6/ e o
dados/embeddings/rascunho/fase6/churrasco_familia.txt.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

BASE_ACENTUADO = Path("dados/embeddings/acentuado/fase6")
CHURRASCO = Path("dados/embeddings/rascunho/fase6/churrasco_familia.txt")
MARCADORES = "—–-\"“”'‘’(« "
LIMITE = 0.10


def normalizar_abertura(linha: str) -> str:
    s = linha.lstrip(MARCADORES)
    m = re.match(r"[^\s]+", s)
    if not m:
        return ""
    return re.sub(r"[^\wÀ-ÿ-]", "", m.group(0).lower())


def main() -> None:
    arquivos = sorted(BASE_ACENTUADO.glob("*.txt")) + [CHURRASCO]
    linhas = Counter()
    falas = Counter()
    total_linhas = 0
    total_falas = 0
    por_arquivo: list[tuple[str, int, int, str, float]] = []

    for arquivo in arquivos:
        n_linhas = n_falas = 0
        aberturas_arquivo: Counter = Counter()
        for linha in arquivo.read_text(encoding="utf-8").splitlines():
            if not linha.strip():
                continue
            total_linhas += 1
            n_linhas += 1
            s = linha.lstrip()
            dialogo = s[:1] in "—–-\""
            if dialogo:
                total_falas += 1
                n_falas += 1
            abertura = normalizar_abertura(linha)
            if not abertura:
                continue
            linhas[abertura] += 1
            aberturas_arquivo[abertura] += 1
            if dialogo:
                falas[abertura] += 1
        top_abertura, top_n = aberturas_arquivo.most_common(1)[0]
        por_arquivo.append(
            (arquivo.name, n_linhas, n_falas, top_abertura, top_n / n_linhas)
        )

    print(f"Arquivos: {len(arquivos)}")
    print(f"Linhas nao vazias: {total_linhas}")
    print(f"Falas estritas: {total_falas} ({100 * total_falas / total_linhas:.1f}%)")
    print()
    print("=== Aberturas no conjunto ===")
    print(f"{'abertura':12} {'linhas':>7} {'% linhas':>9} {'falas':>7} {'% falas':>8}")
    for abertura, n in linhas.most_common(12):
        pct_linhas = 100 * n / total_linhas
        pct_falas = 100 * falas[abertura] / total_falas
        print(f"{abertura:12} {n:>7} {pct_linhas:>8.1f}% {falas[abertura]:>7} {pct_falas:>7.1f}%")

    print()
    print("=== Maior abertura por arquivo ===")
    for nome, n_linhas, n_falas, abertura, pct in por_arquivo:
        print(f"{nome:42} {n_linhas:>4} linhas  {abertura!r:12} {100 * pct:>5.1f}%")

    maior_linhas = max(linhas.values())
    maior_falas = max(falas.values())
    print()
    print(f"Maior abertura de linha: {maior_linhas}/{total_linhas} = "
          f"{100 * maior_linhas / total_linhas:.1f}%")
    print(f"Maior abertura de fala: {maior_falas}/{total_falas} = "
          f"{100 * maior_falas / total_falas:.1f}%")

    falhas = []
    if maior_linhas / total_linhas > LIMITE:
        falhas.append("abertura de linha acima de 10%")
    if maior_falas / total_falas > LIMITE:
        falhas.append("abertura de fala acima de 10%")
    if falhas:
        print("STATUS: FALHOU — " + "; ".join(falhas))
        sys.exit(1)
    print("STATUS: OK — nenhuma abertura passou de 10%.")


if __name__ == "__main__":
    main()
