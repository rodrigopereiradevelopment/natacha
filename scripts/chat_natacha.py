#!/usr/bin/env python3
"""Chat terminal com o modelo Word2Vec treinado com o holdout da fase 6.

Comandos suportados:
-Digite mensagens livres; o modelo sugere completamento por similaridade.
- 'sugerir' ou 'complete' + palavra: mostra as 5 palavras mais similares.
- 'mais_similar' + palavra: mesmo efeito.
- 'exit' ou 'quit': sai do chat.
- 'ajuda': mostra esta mensagem.
"""
from __future__ import annotations

import sys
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


def carregar_modelo():
    modelo_path = Path("dados/embeddings/holdout/fase6/word2vec_fase6.model")
    if not modelo_path.is_file():
        print(f"Erro: modelo nao encontrado em {modelo_path}", file=sys.stderr)
        sys.exit(1)
    print(f"Carregando modelo de {modelo_path}...")
    return Word2Vec.load(str(modelo_path))


def sugerir(modelo, termo):
    try:
        similares = modelo.wv.most_similar(termo, topn=5)
        print(f"  Similares a '{termo}':")
        for palavra, score in similares:
            print(f"    - {palavra} ({score:.4f})")
    except KeyError:
        print(f"  '{termo}' nao encontrado no vocab do modelo.")


def main() -> None:
    modelo = carregar_modelo()
    print("\n=== Chat Natacha (Word2Vec fase 6) ===")
    print("Comandos: 'sugerir X', 'exit', 'quit', 'ajuda'")
    print()

    while True:
        try:
            usuario = input("Natacha> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAté mais!")
            break

        if not usuario:
            continue

        lower = usuario.lower()

        if lower in {"exit", "quit"}:
            print("Até mais!")
            break

        if lower == "ajuda":
            print("Comandos disponiveis:")
            print("  <mensagem qualquer> -> o modelo tenta completar por similaridade")
            print("  sugerir X         -> mostra 5 palavras mais similares a X")
            print("  exit/quit         -> sai do chat")
            print("  ajuda             -> esta mensagem")
            continue

        if lower.startswith("sugerir ") or lower.startswith("complete "):
            termo = usuario.split(None, 1)[1]
            sugerir(modelo, termo)
            continue

        # Modo livre: pegar a primeira palavra e sugerir completamento
        primeira = usuario.split()[0] if usuario.split() else ""
        if primeira:
            try:
                similares = modelo.wv.most_similar(primeira, topn=3)
                print(f"  Completando '{primeira}':")
                for palavra, score in similares:
                    print(f"    - {palavra} ({score:.4f})")
            except KeyError:
                print(f"  '{primeira}' nao no vocab do modelo. Tente 'sugerir <palavra>'.")
        else:
            print("  Ouvindo...")


if __name__ == "__main__":
    main()