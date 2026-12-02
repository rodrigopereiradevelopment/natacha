#!/usr/bin/env python3
"""Cobertura do vocab BPE sobre um texto. Somente leitura.

Tokenização igual a BPETokenizer::encode em
src/embeddings/main_train_eigen.cpp (linhas 83-101): percorre o texto e
corta só em whitespace do locale C (espaço, tab, newline, vertical tab,
form feed, carriage return). Pontuação não é separada.

Cada palavra cai em uma classe, nesta ordem:
  (a) a chave crua existe no vocab
  (b) a chave palavra + "▁" existe no vocab
  (c) <unk> — nenhuma das duas
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
VOCAB_PATH = RAIZ / "dados/embeddings/holdout/fase6/bpe/vocab.json"
MARCA = "▁"
WS = frozenset(" \t\n\v\f\r")
MAX_EXEMPLOS = 20


def tokenizar(texto: str) -> list[str]:
    palavras: list[str] = []
    atual: list[str] = []
    for c in texto:
        if c in WS:
            if atual:
                palavras.append("".join(atual))
                atual = []
        else:
            atual.append(c)
    if atual:
        palavras.append("".join(atual))
    return palavras


def carregar_vocab(caminho: Path) -> dict[str, int]:
    with caminho.open(encoding="utf-8") as f:
        vocab = json.load(f)
    if not isinstance(vocab, dict):
        raise SystemExit(f"vocab não é um objeto JSON: {caminho}")
    return vocab


def classificar(palavras: list[str], vocab: dict[str, int]) -> dict[str, object]:
    n_a = n_b = n_c = 0
    ex_b: list[str] = []
    ex_c: list[str] = []
    vistos_b: set[str] = set()
    vistos_c: set[str] = set()

    for palavra in palavras:
        if palavra in vocab:
            n_a += 1
        elif palavra + MARCA in vocab:
            n_b += 1
            if palavra not in vistos_b and len(ex_b) < MAX_EXEMPLOS:
                vistos_b.add(palavra)
                ex_b.append(palavra)
        else:
            n_c += 1
            if palavra not in vistos_c and len(ex_c) < MAX_EXEMPLOS:
                vistos_c.add(palavra)
                ex_c.append(palavra)

    return {"a": n_a, "b": n_b, "c": n_c, "ex_b": ex_b, "ex_c": ex_c}


def fracao(parte: int, total: int) -> str:
    if total == 0:
        return "0"
    return f"{parte / total:.6f}"


def relatar(caminho_texto: Path, total: int, r: dict[str, object]) -> None:
    n_a = int(r["a"])
    n_b = int(r["b"])
    n_c = int(r["c"])
    print(f"arquivo: {caminho_texto}")
    print(f"total de palavras: {total}")
    print(f"(a) chave crua: {n_a} ({fracao(n_a, total)})")
    print(f"(b) palavra+▁: {n_b} ({fracao(n_b, total)})")
    print(f"(c) <unk>: {n_c} ({fracao(n_c, total)})")
    print("(c) exemplos:")
    for exemplo in r["ex_c"]:
        print(f"  {exemplo}")
    print("(b) exemplos:")
    for exemplo in r["ex_b"]:
        print(f"  {exemplo}")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(
            "uso: python3 scripts/diagnostico/cobertura_vocab.py <arquivo.txt>",
            file=sys.stderr,
        )
        return 2

    caminho_texto = Path(argv[1])
    if not VOCAB_PATH.is_file():
        print(f"vocab ausente: {VOCAB_PATH}", file=sys.stderr)
        return 1
    if not caminho_texto.is_file():
        print(f"texto ausente: {caminho_texto}", file=sys.stderr)
        return 1

    vocab = carregar_vocab(VOCAB_PATH)
    texto = caminho_texto.read_text(encoding="utf-8")
    palavras = tokenizar(texto)
    relatar(caminho_texto, len(palavras), classificar(palavras, vocab))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
