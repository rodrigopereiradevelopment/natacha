#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Varre o Unicode e lista onde o nmt_nfkc do sentencepiece difere do NFKC.

O normalizador C++ (src/embeddings/nfkc.hpp) reproduz NFKC + alguns ajustes
fixos. O nmt_nfkc do sentencepiece usa uma tabela propria, que difere do
NFKC em poucos codepoints (controles C1, marcas de direcao, U+FF5E, ...).

Este script compara, codepoint a codepoint:

    nosso_normalizador(cp)  x  sp.normalize(cp)

e grava scripts/dados/nfkc_overrides.json com os casos divergentes, para
serem embutidos em nfkc_tabela.hpp por gerar_nfkc_header.py.

O codepoint e isolado entre dois CJK starters (U+4E00/U+4E8C), que nao
compõem com marcas combinantes nem com espacos.

Uso:
  python3 scripts/dados/varre_nfkc_sp.py \
      --model dados/embeddings/bpe_16k/bpe_16k.model \
      --saida scripts/dados/nfkc_overrides.json
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

UP = "\u2581"
ESQ, DIR = "\u4e00", "\u4e8c"

# Ajustes fixos do nfkc.hpp (mantidos em sincronia com src/embeddings/nfkc.hpp).
ESPACO = {"\ufffd", "\u200b", "\u200c", "\ufeff", "\u2028", "\u2029"}


def nosso_cp(cp: int) -> str:
    ch = chr(cp)
    if ch in ESPACO or "\t" <= ch <= "\r":
        return " "
    if ("\x01" <= ch <= "\x08") or ("\x0e" <= ch <= "\x1f") or ch == "\x7f":
        return ""
    return unicodedata.normalize("NFKC", ch)


def sp_cp(sp, cp: int) -> str:
    n = sp.normalize(ESQ + chr(cp) + DIR)
    if not (n.startswith(ESQ) and n.endswith(DIR + UP)):
        raise SystemExit(f"sentidela inesperada em U+{cp:04X}: {n!r}")
    return n[len(ESQ):-(len(DIR) + len(UP))].replace(UP, " ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--saida", type=Path, default=Path("scripts/dados/nfkc_overrides.json"))
    args = ap.parse_args()

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(args.model))
    difs = {}
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        a, b = nosso_cp(cp), sp_cp(sp, cp)
        if a != b:
            difs[f"{cp:04X}"] = b

    args.saida.write_text(
        json.dumps(difs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{args.saida}: {len(difs)} overrides")
    for k, v in difs.items():
        print(f"  U+{k}: {nosso_cp(int(k, 16))!r} -> {v!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
