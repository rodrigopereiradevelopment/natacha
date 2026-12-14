#!/usr/bin/env python3
# scripts/dados/amostrar_auditoria.py
"""Amostra linhas longas para auditoria manual (reservoir sampling, seed fixa).

Grava um arquivo legível com o texto completo de cada linha amostrada, para
que a taxa de boilerplate seja lida manualmente e não apenas por regex.

Uso:
  python3 scripts/dados/amostrar_auditoria.py \
      --arquivo dados/embeddings/limpo/gigaverbo_1b_limpo_v2.txt \
      --n 120 --seed 42 --saida /tmp/opencode/amostra_120.txt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arquivo", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-palavras", type=int, default=61,
                    help="Só amostra linhas com pelo menos este número de palavras.")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    reservatorio: list[str] = []
    vistos = 0
    total_linhas = 0
    total_palavras = 0
    longas = 0

    with open(args.arquivo, "r", encoding="utf-8", errors="replace") as f:
        for linha in f:
            total_linhas += 1
            t = linha.strip()
            if not t:
                continue
            palavras = len(t.split())
            total_palavras += palavras
            if palavras < args.min_palavras:
                continue
            longas += 1
            vistos += 1
            if len(reservatorio) < args.n:
                reservatorio.append(t)
            else:
                j = rng.randrange(vistos)
                if j < args.n:
                    reservatorio[j] = t

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.saida, "w", encoding="utf-8") as out:
        out.write(f"# amostra seed={args.seed} n={len(reservatorio)} "
                  f"arquivo={args.arquivo}\n")
        for i, t in enumerate(reservatorio, 1):
            out.write(f"\n===== LINHA {i:03d} ({len(t.split())} palavras) =====\n")
            out.write(t + "\n")

    meta = {
        "arquivo": str(args.arquivo),
        "saida": str(args.saida),
        "seed": args.seed,
        "n": len(reservatorio),
        "min_palavras": args.min_palavras,
        "linhas_total": total_linhas,
        "linhas_longas": longas,
        "palavras_total": total_palavras,
    }
    args.saida.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
