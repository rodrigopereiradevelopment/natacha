#!/usr/bin/env python3
# scripts/dados/completar_1b.py
"""Completa um corpus limpo até a meta de 1B de palavras com outro corpus limpo.

Usado quando a limpeza conservadora remove mais palavras do que o esperado.
As linhas do corpus de complemento são amostradas com seed fixa (sem repetição)
e gravadas no mesmo formato do arquivo base: uma linha de texto seguida de uma
linha em branco.

Uso:
  python3 scripts/dados/completar_1b.py \
      --base dados/embeddings/limpo/gigaverbo_1b_limpo_v2.txt \
      --complemento dados/embeddings/limpo/gigaverbo_50M_limpo.txt \
      --saida dados/embeddings/limpo/gigaverbo_1b_limpo_v3.txt \
      --palavras-base 991234567 \
      --meta 1001000000
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path


def contar_palavras(caminho: Path) -> int:
    total = 0
    with open(caminho, "r", encoding="utf-8", errors="replace") as f:
        for linha in f:
            t = linha.strip()
            if t:
                total += len(t.split())
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="Completa corpus limpo até 1B.")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--complemento", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--palavras-base", type=int, default=0,
                    help="Palavras já contadas na base (0 = conta agora).")
    ap.add_argument("--meta", type=int, default=1_001_000_000,
                    help="Alvo de palavras (padrão: 1.001.000.000).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-linhas", type=int, default=0,
                    help="Limita a leitura do complemento (0 = tudo).")
    args = ap.parse_args()

    if not args.base.is_file() or not args.complemento.is_file():
        print("ERRO: arquivo base ou complemento não encontrado", file=sys.stderr)
        return 1
    if args.saida.exists():
        print(f"ERRO: saída já existe, não sobrescrevo: {args.saida}", file=sys.stderr)
        return 1

    inicio = time.time()
    palavras_base = args.palavras_base
    if not palavras_base:
        print("Contando palavras da base...", flush=True)
        palavras_base = contar_palavras(args.base)
    falta = max(args.meta - palavras_base, 0)
    print(f"Base: {palavras_base:,} palavras; faltam {falta:,} para {args.meta:,}.",
          flush=True)
    if falta == 0:
        print("Nada a completar.", flush=True)
        return 0

    print("Lendo complemento...", flush=True)
    linhas: list[str] = []
    with open(args.complemento, "r", encoding="utf-8", errors="replace") as f:
        for linha in f:
            t = linha.strip()
            if not t:
                continue
            linhas.append(t)
            if args.max_linhas and len(linhas) >= args.max_linhas:
                break
    print(f"Complemento: {len(linhas):,} linhas não vazias.", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(linhas)

    print(f"Copiando base para {args.saida}...", flush=True)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.base, args.saida)

    # Garante exatamente uma linha em branco entre a base e o complemento.
    with open(args.saida, "rb") as bf:
        bf.seek(0, 2)
        fim = bf.tell()
        bf.seek(max(0, fim - 2))
        cauda = bf.read()

    adicionadas = 0
    palavras_add = 0
    with open(args.saida, "a", encoding="utf-8", newline="\n") as out:
        if not cauda.endswith(b"\n\n"):
            out.write("\n" if cauda.endswith(b"\n") else "\n\n")
        for t in linhas:
            if palavras_add >= falta:
                break
            out.write(t + "\n\n")
            adicionadas += 1
            palavras_add += len(t.split())

    total = palavras_base + palavras_add
    print(f"Adicionadas: {adicionadas:,} linhas / {palavras_add:,} palavras.", flush=True)
    print(f"Total final: {total:,} palavras.", flush=True)
    print(f"Tempo: {time.time() - inicio:.1f} s", flush=True)

    meta = {
        "base": str(args.base),
        "complemento": str(args.complemento),
        "saida": str(args.saida),
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "palavras_base": palavras_base,
        "palavras_complemento": palavras_add,
        "palavras_totais": total,
        "meta_palavras": args.meta,
        "linhas_adicionadas": adicionadas,
        "linhas_disponiveis_complemento": len(linhas),
        "seed": args.seed,
        "duracao_s": round(time.time() - inicio, 1),
    }
    args.saida.with_suffix(".complemento.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
