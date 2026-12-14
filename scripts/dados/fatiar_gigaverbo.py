#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fatia o corpus GigaVerbo (uma linha por documento) em chunks de treino.

- Descarta linhas vazias.
- Exclui linhas que batem com o holdout antigo (prefixo de 120 chars) para nao
  vazar avaliacao.
- Reagrupa o texto em chunks de ate --limite-palavras palavras, respeitando
  fim de frase. Isso evita que linhas longas sejam truncadas no treino.
- Reserva 1 a cada --holdout-1-em chunks para o holdout novo.

Uso:
  python3 scripts/dados/fatiar_gigaverbo.py \
    --entrada dados/embeddings/limpo/gigaverbo_1b_limpo_v2_refinado.txt \
    --saida-dir dados/embeddings/limpo/gigaverbo_v2_chunks \
    --limite-palavras 150 --holdout-1-em 2000
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

RE_FRASE = re.compile(r"(?<=[.!?…])\s+")


def dividir_chunks(texto, limite, min_tail=25):
    frases = [s for s in RE_FRASE.split(texto) if s]
    chunks = []
    atual = []
    for frase in frases:
        palavras = frase.split()
        if not palavras:
            continue
        if atual and len(atual) + len(palavras) > limite:
            chunks.append(atual)
            atual = []
        if len(palavras) > limite:
            for i in range(0, len(palavras), limite):
                pedaco = palavras[i:i + limite]
                if len(pedaco) == limite:
                    chunks.append(pedaco)
                else:
                    atual = pedaco
        else:
            atual.extend(palavras)
    if atual:
        chunks.append(atual)
    if len(chunks) >= 2 and len(chunks[-1]) < min_tail:
        chunks[-2].extend(chunks.pop())
    return [" ".join(c) for c in chunks if c]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def prefixos_holdout(path, n=120):
    s = set()
    p = Path(path)
    if not p.exists():
        return s
    with open(p, encoding="utf-8", errors="replace") as f:
        for linha in f:
            linha = " ".join(linha.split())
            if linha:
                s.add(linha[:n])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--saida-dir", required=True)
    ap.add_argument("--limite-palavras", type=int, default=150)
    ap.add_argument("--holdout-1-em", type=int, default=2000)
    ap.add_argument("--holdout-antigo", default="dados/embeddings/holdout/fase6/holdout_geral.txt")
    ap.add_argument("--amostra", type=int, default=100)
    args = ap.parse_args()

    saida = Path(args.saida_dir)
    saida.mkdir(parents=True, exist_ok=True)
    treino = saida / "gigaverbo_treino.txt"
    holdout = saida / "gigaverbo_holdout.txt"
    amostra = saida / f"amostra_gigaverbo.txt"

    proibidos = prefixos_holdout(args.holdout_antigo)
    print(f"prefixos do holdout antigo: {len(proibidos)}")

    stats = {
        "entrada": str(Path(args.entrada).resolve()),
        "limite_palavras": args.limite_palavras,
        "holdout_1_em": args.holdout_1_em,
        "linhas_lidas": 0, "linhas_vazias": 0,
        "linhas_no_holdout_antigo": 0,
        "chunks": 0, "chunks_holdout": 0,
        "palavras_treino": 0, "palavras_holdout": 0,
    }

    with open(args.entrada, encoding="utf-8", errors="replace") as f, \
         open(treino, "w", encoding="utf-8") as ftr, \
         open(holdout, "w", encoding="utf-8") as fho, \
         open(amostra, "w", encoding="utf-8") as fam:
        idx = 0
        for linha in f:
            stats["linhas_lidas"] += 1
            linha = linha.strip()
            if not linha:
                stats["linhas_vazias"] += 1
                continue
            normal = " ".join(linha.split())
            if normal[:120] in proibidos:
                stats["linhas_no_holdout_antigo"] += 1
                continue
            for chunk in dividir_chunks(normal, args.limite_palavras):
                idx += 1
                if args.holdout_1_em > 0 and idx % args.holdout_1_em == 0:
                    fho.write(chunk + "\n")
                    stats["chunks_holdout"] += 1
                    stats["palavras_holdout"] += len(chunk.split())
                else:
                    ftr.write(chunk + "\n")
                    stats["chunks"] += 1
                    stats["palavras_treino"] += len(chunk.split())
                    if stats["chunks"] <= args.amostra:
                        fam.write(chunk + "\n")
            if stats["linhas_lidas"] % 1000000 == 0:
                print(f"  linhas={stats['linhas_lidas']:,} chunks={stats['chunks']:,} "
                      f"palavras={stats['palavras_treino']:,}", flush=True)

    stats["treino_path"] = str(treino)
    stats["holdout_path"] = str(holdout)
    stats["treino_sha256"] = sha256(treino)
    stats["holdout_sha256"] = sha256(holdout)
    (saida / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
