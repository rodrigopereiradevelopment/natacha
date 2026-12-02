#!/usr/bin/env python3
"""Validacao do treino pequeno da fase 6.

- Treina bigrama com suavizacao add-1 sobre treino.txt e calcula perplexidade
  no holdout.txt.
- Treina Word2Vec sobre treino.txt e mede taxa de OOV e similaridade media no
  holdout.
"""
from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from gensim.models import Word2Vec

TREINO = Path("dados/embeddings/holdout/fase6/treino.txt")
HOLDOUT = Path("dados/embeddings/holdout/fase6/holdout.txt")
MODELO = Path("dados/embeddings/holdout/fase6/word2vec_fase6.model")


def remover_acentos(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )


def tokenizar(texto: str) -> list[str]:
    texto = remover_acentos(texto.lower())
    tokens = re.findall(r"[a-z0-9][a-z0-9.+#_-]*", texto)
    return [t.strip(".-_") for t in tokens if t.strip(".-_")]


def frases(caminho: Path) -> list[list[str]]:
    resultado = []
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if linha and not linha.startswith("#"):
            toks = tokenizar(linha)
            if len(toks) >= 3:
                resultado.append(toks)
    return resultado


def perplexidade_bigrama(treino: list[list[str]], holdout: list[list[str]]) -> float:
    contagens = Counter()
    contexto = Counter()
    for frase in treino:
        for a, b in zip(frase, frase[1:]):
            contagens[(a, b)] += 1
            contexto[a] += 1
    vocab = set()
    for frase in treino + holdout:
        vocab.update(frase)
    v = len(vocab) + 1  # +1 para UNK

    log_probs = []
    for frase in holdout:
        for a, b in zip(frase, frase[1:]):
            c = contagens.get((a, b), 0)
            ctx = contexto.get(a, 0)
            p = (c + 1) / (ctx + v)
            log_probs.append(math.log(p))
    return math.exp(-sum(log_probs) / len(log_probs))


def main() -> None:
    treino = frases(TREINO)
    holdout = frases(HOLDOUT)
    print(f"treino: {len(treino)} frases")
    print(f"holdout: {len(holdout)} frases")

    ppl = perplexidade_bigrama(treino, holdout)
    print(f"\nBigrama add-1 — perplexidade no holdout: {ppl:.2f}")

    modelo = Word2Vec(
        sentences=treino,
        vector_size=64,
        window=5,
        min_count=3,
        workers=4,
        epochs=5,
        sg=1,
        negative=5,
    )
    modelo.save(str(MODELO))
    print(f"Word2Vec salvo em: {MODELO}")

    vocab = set(modelo.wv.index_to_key)
    oov = total = 0
    for frase in holdout:
        for tok in frase:
            total += 1
            if tok not in vocab:
                oov += 1
    print(f"\nWord2Vec — vocab: {len(vocab)} tokens")
    print(f"Word2Vec — OOV no holdout: {oov}/{total} ({100 * oov / total:.1f}%)")

    exemplos = ["python", "rust", "gpt", "gemini", "qwen", "natacha", "felix"]
    print("\nSimilaridade (top 3):")
    for termo in exemplos:
        try:
            sim = modelo.wv.most_similar(termo, topn=3)
            print(f"  {termo}: {[(p, round(s, 3)) for p, s in sim]}")
        except KeyError:
            print(f"  {termo}: fora do vocab")


if __name__ == "__main__":
    main()