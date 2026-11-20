#!/usr/bin/env python3
"""Remove cabeçalhos ``CENA N`` de um arquivo de cenas da fase 6.

A limpeza remove apenas linhas cujo conteúdo começa com ``CENA``, ``Cena``
ou ``cena`` seguido de número. O restante do texto é preservado, incluindo
linhas em branco internas.

Uso:
    python3 scripts/normalizacao/limpar_cenas_fase6.py ORIGEM DESTINO
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

CENA_RE = re.compile(r"^(?:CENA|Cena|cena)\s*\d+")


def limpar(texto: str) -> tuple[str, int]:
    linhas = texto.splitlines()
    mantidas = [linha for linha in linhas if not CENA_RE.match(linha.strip())]
    removidas = len(linhas) - len(mantidas)
    return "\n".join(mantidas).strip() + "\n", removidas


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove cabeçalhos CENA N preservando o restante do arquivo."
    )
    parser.add_argument("origem", type=Path)
    parser.add_argument("destino", type=Path)
    args = parser.parse_args()

    texto = args.origem.read_text(encoding="utf-8", errors="replace")
    limpo, removidas = limpar(texto)

    if CENA_RE.search(limpo, re.MULTILINE):
        raise SystemExit("Ainda há cabeçalho CENA N no resultado; abortando.")

    args.destino.parent.mkdir(parents=True, exist_ok=True)
    args.destino.write_text(limpo, encoding="utf-8")
    print(f"{args.origem} -> {args.destino}")
    print(f"cabeçalhos removidos: {removidas}")


if __name__ == "__main__":
    main()
