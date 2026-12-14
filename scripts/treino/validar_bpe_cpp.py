#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Valida a paridade entre o BPE do sentencepiece e o BPETokenizer do C++.

O C++ (treino/medicao/chat) infere a ordem dos merges pelos IDs do
vocab.json. Isso so e valido se o sentencepiece ordenar as pecas por
prioridade de merge. Este script compara, linha a linha:

  sp.encode(linha, out_type=int)  vs  encode_bpe (C++)

e reporta a taxa de linhas com ids identicos. Tokens especiais de controle
(<|user|>, <|assistant|>, ...) ficam de fora da amostra: o C++ ainda nao
trata simbolos de usuario embutidos no texto (isso e do SFT).

Uso:
  python3 scripts/treino/validar_bpe_cpp.py \
    --model dados/embeddings/bpe_16k/bpe_16k.model \
    --vocab-json dados/embeddings/bpe_16k/vocab_16k.json \
    --amostra dados/embeddings/bpe_16k/amostra_tokenizer_16k.txt \
    --n 2000 --bin /tmp/opencode/encode_bpe
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

try:
    import sentencepiece as spm
except ImportError:
    spm = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--vocab-json", type=Path, required=True)
    ap.add_argument("--amostra", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bin", default="/tmp/opencode/encode_bpe")
    ap.add_argument("--min-taxa", type=float, default=0.995)
    ap.add_argument("--mostrar", type=int, default=5)
    args = ap.parse_args()

    if spm is None:
        print("sentencepiece nao instalado", file=sys.stderr)
        return 1
    sp = spm.SentencePieceProcessor(model_file=str(args.model))

    rng = random.Random(args.seed)
    linhas = []
    with open(args.amostra, encoding="utf-8", errors="replace") as f:
        for i, linha in enumerate(f):
            linha = linha.rstrip("\n")
            if not linha.strip():
                continue
            if any(tok in linha for tok in ("<|user|>", "<|assistant|>",
                                            "<|unk|>", "<|bos|>",
                                            "<|eos|>", "<|pad|>")):
                continue
            # reservoir sampling para nao carregar o arquivo inteiro
            if len(linhas) < args.n:
                linhas.append(linha)
            else:
                j = rng.randrange(i + 1)
                if j < args.n:
                    linhas[j] = linha

    if not linhas:
        print("amostra vazia", file=sys.stderr)
        return 1

    proc = subprocess.run([args.bin, str(args.vocab_json)],
                          input="\n".join(linhas) + "\n",
                          capture_output=True, text=True)
    if proc.returncode != 0:
        print("encode_bpe falhou:\n" + proc.stderr, file=sys.stderr)
        return 1
    saida = proc.stdout.splitlines()
    if len(saida) != len(linhas):
        print(f"ERRO: {len(saida)} linhas do C++ para {len(linhas)} linhas",
              file=sys.stderr)
        return 1

    iguais = 0
    diff_tokens = 0
    exemplos = []
    for linha, cpp in zip(linhas, saida):
        ids_cpp = [int(x) for x in cpp.split()] if cpp.strip() else []
        ids_sp = sp.encode(linha, out_type=int)
        if ids_cpp == ids_sp:
            iguais += 1
        else:
            diff_tokens += abs(len(ids_cpp) - len(ids_sp))
            if len(exemplos) < args.mostrar:
                exemplos.append((linha, ids_sp, ids_cpp))

    taxa = iguais / len(linhas)
    print(f"linhas comparadas: {len(linhas)}")
    print(f"identicas:         {iguais} ({taxa*100:.3f}%)")
    print(f"divergentes:       {len(linhas)-iguais}")
    print(f"diferenca media de tokens nas divergentes: "
          f"{diff_tokens / max(1, len(linhas)-iguais):.3f}")
    for linha, a, b in exemplos:
        print("\n--- exemplo ---")
        print("texto:", linha[:200])
        print("sp :", a[:40], "..." if len(a) > 40 else "")
        print("cpp:", b[:40], "..." if len(b) > 40 else "")
    if taxa < args.min_taxa:
        print(f"\nFALHOU: taxa {taxa*100:.3f}% < {args.min_taxa*100:.2f}%",
              file=sys.stderr)
        return 2
    print("\nparidade OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
