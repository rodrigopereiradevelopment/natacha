#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lista composicoes canonicas que o nmt_nfkc do sentencepiece NAO aplica.

O normalizador C++ compõe todos os pares de decomposicao canonica de 2 partes
(tabela kComp, gerada do unicodedata). O sentencepiece, na pratica, deixa
261 desses pares separados -- tipicamente diacriticos duplos de Latin
Extended (ex.: U+00DC + U+0304 -> U+01D5), alem de ligaduras de compatibilidade
como vav + dagesh (U+05D5 + U+05BC -> U+FB4B).

Este script testa cada par e grava scripts/dados/nfkc_comp_excl.json, usado
por gerar_nfkc_header.py para filtrar kComp.

Uso:
  python3 scripts/dados/varre_comp_sp.py \
      --model dados/embeddings/bpe_16k/bpe_16k.model \
      --saida scripts/dados/nfkc_comp_excl.json
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

UP = "\u2581"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--saida", type=Path,
                    default=Path("scripts/dados/nfkc_comp_excl.json"))
    args = ap.parse_args()

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(args.model))
    excl: dict[str, list[str]] = {}
    total = 0
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        d = unicodedata.decomposition(chr(cp))
        if not d or d.startswith("<"):
            continue
        parts = d.split()
        if len(parts) != 2:
            continue
        total += 1
        s = "".join(chr(int(x, 16)) for x in parts)
        nfkc = unicodedata.normalize("NFKC", s).rstrip(" ")
        deles = sp.normalize(s).replace(UP, " ").rstrip(" ")
        if nfkc != deles:
            excl.setdefault(parts[0].upper(), []).append(parts[1].upper())

    for k in excl:
        excl[k] = sorted(set(excl[k]))
    args.saida.write_text(
        json.dumps(excl, indent=1) + "\n", encoding="utf-8")
    n = sum(len(v) for v in excl.values())
    print(f"{args.saida}: {n}/{total} pares sem composicao")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
