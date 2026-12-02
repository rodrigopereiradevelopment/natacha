#!/usr/bin/env python3
"""Treino Word2Vec pequeno usando holdout da fase 6.

Carrega treino.txt, treina Word2Vec e salva modelo. Exibe exemplos de
similaridade para validar que o vocab foi aprendido.

Saída: dados/embeddings/holdout/fase6/word2vec_fase6.model
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import unicodedata
import re
from gensim.models import Word2Vec


def remover_acentos(texto):
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def tokenizar_natacha(texto):
    texto = remover_acentos(texto.lower())
    tokens = re.findall(r"[a-z0-9][a-z0-9.+#_-]*", texto)
    tokens = [t.strip(".-_") for t in tokens]
    return [t for t in tokens if t]


def main() -> None:
    treino_path = Path("dados/embeddings/holdout/fase6/treino.txt")
    if not treino_path.is_file():
        print(f"Erro: {treino_path} nao encontrado.", file=sys.stderr)
        sys.exit(1)

    print("Carregando treino fase6...")
    frases = []
    with open(treino_path, "r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if linha and not linha.startswith("#"):
                toks = tokenizar_natacha(linha)
                if len(toks) >= 3:
                    frases.append(toks)

    n_frases = len(frases)
    print(f"Frases carregadas: {n_frases:,}")

    print("\nTreinando Word2Vec fase6 (d=64, w=5, epochs=5, neg=5, sg=1)...")
    inicio = time.time()

    model = Word2Vec(
        sentences=frases,
        vector_size=64,
        window=5,
        min_count=3,
        workers=4,
        epochs=5,
        sg=1,
        negative=5,
    )

    duracao = time.time() - inicio
    print(f"Treino finalizado em {duracao:.1f}s")

    # Salvar modelo
    modelo_out = Path("dados/embeddings/holdout/fase6/word2vec_fase6.model")
    model.save(str(modelo_out))
    print(f"Modelo salvo em: {modelo_out}")

    # Exemplos de similaridade (top 5) para termos conhecidos do corpus
    termos_teste = ["python", "rust", "gpt", "gemini", "qwen", "C++", "lstm", "treinar"]
    print("\n=== Similaridade (top 5) ===")
    for termo in termos_teste:
        try:
            similar = model.wv.most_similar(termo, topn=5)
            print(f"  {termo}: {similar}")
        except KeyError:
            print(f"  {termo}: nao encontrado no vocab treinado (possivelmente muito raro)")


if __name__ == "__main__":
    main()