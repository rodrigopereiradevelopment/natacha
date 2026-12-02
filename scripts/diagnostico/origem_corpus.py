#!/usr/bin/env python3
"""Origem de treino_final.txt e parâmetros do BPE. Somente leitura.

Reconstrói a mistura de scripts/treino/montar_treino_final.py
(comando documentado em dados/embeddings/aprovado/fase6/README.md)
e lê scripts/treino/train_bpe.py. Não grava nada além do stdout.
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
MANIFESTO = RAIZ / "docs/arquitetura/corpus_fase6.md"
MONTAR = RAIZ / "scripts/treino/montar_treino_final.py"
TRAIN_BPE = RAIZ / "scripts/treino/train_bpe.py"
VOCAB = RAIZ / "dados/embeddings/holdout/fase6/bpe/vocab.json"
TREINO_FINAL = RAIZ / "dados/embeddings/treino_final.txt"
GIGAVERBO = RAIZ / "dados/embeddings/limpo/gigaverbo_50M_limpo.txt"
LORE_DIR = RAIZ / "dados/embeddings/aprovado/fase6"
MAX_GIGAVERBO = 5_000_000
MAX_POR_BLOCO = 128
SEED = 42
MARCA = "▁"


def _carregar_montar():
    spec = importlib.util.spec_from_file_location("montar_treino_final", MONTAR)
    if spec is None or spec.loader is None:
        raise SystemExit(f"não foi possível carregar {MONTAR}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arquivos_persona_secao4(texto: str) -> list[str]:
    """Nomes citados na seção 4 do manifesto (tabela de hashes + churrasco)."""
    inicio = texto.find("\n## 4. ")
    fim = texto.find("\n### 4.1 ")
    if inicio < 0 or fim < 0:
        raise SystemExit("seção 4 não encontrada no manifesto")
    secao = texto[inicio:fim]
    nomes = []
    for linha in secao.splitlines():
        m = re.match(r"\| `([^`]+)`", linha)
        if m and m.group(1) != "Arquivo":
            nomes.append(m.group(1).split(" (")[0])
    if "churrasco_familia" in secao and "churrasco_familia" not in nomes:
        nomes.append("churrasco_familia")
    return nomes


def montar_blocos(mod) -> tuple[list[tuple[str, str, str]], dict[str, dict[str, int]]]:
    """Replica a montagem: blocos (texto, fonte, caminho) na ordem embaralhada.

    Cada arquivo de lore entra inteiro, como em montar_treino_final.py.
    O GigaVerbo entra em blocos de até 128 palavras, até 5_000_000 palavras.
    """
    lore_files = sorted(LORE_DIR.glob("*.txt"))
    if not lore_files:
        raise SystemExit(f"nenhum .txt em {LORE_DIR}")

    contagem: dict[str, dict[str, int]] = {}
    lore_itens: list[tuple[str, str, str]] = []
    for caminho in lore_files:
        texto = caminho.read_text(encoding="utf-8").strip()
        if not texto:
            continue
        fonte = caminho.name
        linhas = texto.split("\n")
        contagem[fonte] = {
            "linhas": len(linhas),
            "separadores": 1,
            "palavras": len(texto.split()),
            "blocos": 1,
        }
        lore_itens.append((texto, fonte, str(caminho.relative_to(RAIZ))))

    gv_blocos, gv_palavras = mod.carregar_gigaverbo(
        GIGAVERBO, MAX_GIGAVERBO, MAX_POR_BLOCO
    )
    contagem["gigaverbo"] = {
        "linhas": len(gv_blocos),
        "separadores": len(gv_blocos),
        "palavras": gv_palavras,
        "blocos": len(gv_blocos),
    }
    gv_caminho = str(GIGAVERBO.relative_to(RAIZ))
    itens = [(bloco, "gigaverbo", gv_caminho) for bloco in gv_blocos] + lore_itens

    rng = random.Random(SEED)
    rng.shuffle(itens)
    return itens, contagem


def expandir_linhas(itens: list[tuple[str, str, str]]) -> tuple[list[str], list[str]]:
    """Cada bloco vira o seu texto mais a linha em branco que o montador grava."""
    linhas: list[str] = []
    fontes: list[str] = []
    for texto, fonte, _caminho in itens:
        for linha in texto.split("\n"):
            linhas.append(linha)
            fontes.append(fonte)
        linhas.append("")
        fontes.append(fonte)
    return linhas, fontes


def relatar_origem(mod) -> None:
    manifesto = MANIFESTO.read_text(encoding="utf-8")
    secao4 = arquivos_persona_secao4(manifesto)
    print("=== 1. Origem de dados/embeddings/treino_final.txt ===")
    print("Manifesto: docs/arquitetura/corpus_fase6.md, seção 4")
    print(f"Arquivos de persona citados na seção 4 ({len(secao4)}):")
    for nome in secao4:
        print(f"  {nome}")
    print(
        "Pedaço de GigaVerbo (cabeçalho de scripts/treino/montar_treino_final.py "
        "e dados/embeddings/aprovado/fase6/README.md):"
    )
    print(f"  arquivo: {GIGAVERBO.relative_to(RAIZ)}")
    print(f"  palavras: primeiras {MAX_GIGAVERBO}")
    print(f"  bloco: até {MAX_POR_BLOCO} palavras por linha não vazia")
    print(f"  lore: {LORE_DIR.relative_to(RAIZ)}/*.txt, cada arquivo é um bloco")
    print(f"  mistura: random.Random({SEED}).shuffle")
    print(
        "Nota: o README da raiz documenta outro comando "
        "(--lore-dir dados/embeddings/limpo/fase6 e --max-gigaverbo-tokens 1000000). "
        "O padrão de argparse também é 1000000. A contagem abaixo usa 5000000 + aprovado/fase6."
    )

    itens, contagem = montar_blocos(mod)
    linhas, fontes = expandir_linhas(itens)
    reconstruido = "".join(
        texto + "\n\n" for texto, _fonte, _caminho in itens
    )
    atual = TREINO_FINAL.read_text(encoding="utf-8")
    print(f"reconstrução igual ao arquivo: {reconstruido == atual}")
    if reconstruido != atual:
        print(f"  bytes reconstruídos: {len(reconstruido.encode('utf-8'))}")
        print(f"  bytes do arquivo: {len(atual.encode('utf-8'))}")

    print("Contagem por fonte (linha = linha gravada; separador = \\n\\n do montador):")
    palavras_persona = 0
    linhas_persona = 0
    sep_persona = 0
    for fonte in sorted(k for k in contagem if k != "gigaverbo"):
        c = contagem[fonte]
        palavras_persona += c["palavras"]
        linhas_persona += c["linhas"]
        sep_persona += c["separadores"]
        print(
            f"  persona {fonte}: linhas={c['linhas']} separadores={c['separadores']} "
            f"palavras={c['palavras']}"
        )
    gv = contagem["gigaverbo"]
    print(
        f"  gigaverbo: blocos={gv['blocos']} linhas={gv['linhas']} "
        f"separadores={gv['separadores']} palavras={gv['palavras']}"
    )
    total_palavras = palavras_persona + gv["palavras"]
    total_linhas = linhas_persona + sep_persona + gv["linhas"] + gv["separadores"]
    print(f"total de linhas (conteúdo + separadores): {total_linhas}")
    print(f"linhas lidas na expansão: {len(linhas)}")
    print(f"total de palavras: {total_palavras}")
    print(
        "proporção persona/GigaVerbo (palavras): "
        f"{palavras_persona}/{gv['palavras']} = "
        f"{palavras_persona / gv['palavras']:.6f} "
        f"(persona {palavras_persona / total_palavras:.6f}, "
        f"GigaVerbo {gv['palavras'] / total_palavras:.6f})"
    )
    linhas_gv = gv["linhas"]
    print(
        "proporção persona/GigaVerbo (linhas de conteúdo, sem separador): "
        f"{linhas_persona}/{linhas_gv} = {linhas_persona / linhas_gv:.6f}"
    )

    rng = random.Random(SEED)
    escolhas = rng.sample(range(len(linhas)), 20)
    print(f"Amostra de 20 linhas (random.Random({SEED}).sample, índice 1-based):")
    for indice in escolhas:
        trecho = linhas[indice].replace("\t", " ")
        if len(trecho) > 120:
            trecho = trecho[:120] + "..."
        marca = "separador" if linhas[indice] == "" else "conteúdo"
        print(f"  linha {indice + 1} [{marca}] fonte={fontes[indice]}: {trecho!r}")


def relatar_bpe() -> None:
    codigo = TRAIN_BPE.read_text(encoding="utf-8")
    print("=== 2. scripts/treino/train_bpe.py ===")
    tem_preprocesso = bool(
        re.search(r"re\.sub|punctuation|pontua|split_by_punct", codigo)
    )
    print(f"pontuação separada antes do treino: {'SIM' if tem_preprocesso else 'NÃO'}")
    print("O arquivo é passado inteiro a SentencePieceTrainer.train, sem pré-processar pontuação.")
    print("Trecho:")
    for numero, linha in enumerate(codigo.splitlines(), start=1):
        if 46 <= numero <= 67:
            print(f"  {numero}: {linha}")

    print(f"marcador de whitespace: U+2581 {MARCA!r}, posição = sufixo")
    print("flag: treat_whitespace_as_suffix=True (linha 59)")
    vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    sufixo = [k for k in vocab if k.endswith(MARCA) and k != MARCA]
    prefixo = [k for k in vocab if k.startswith(MARCA) and k != MARCA]
    isolado = MARCA in vocab
    print(
        f"vocab.json: {len(vocab)} chaves, sufixo ▁={len(sufixo)}, "
        f"prefixo ▁={len(prefixo)}, peça isolada ▁={isolado}"
    )
    print("exemplos de chave: " + ", ".join(repr(k) for k in list(vocab)[:8]))
    consistente = len(sufixo) > 0 and len(prefixo) == 0
    print(
        "consistente com treat_whitespace_as_suffix: "
        f"{'SIM' if consistente else 'NÃO'}"
        + (" (a peça isolada ▁ vem de allow_whitespace_only_pieces)" if isolado else "")
    )

    m = re.search(r'^TREINO = Path\("([^"]+)"\)', codigo, re.M)
    caminho = m.group(1) if m else "(não encontrado)"
    print(f"corpus de entrada (default de --input): {caminho}")
    print("Não é dados/embeddings/treino_final.txt.")


def main() -> int:
    for caminho in (MANIFESTO, MONTAR, TRAIN_BPE, VOCAB, TREINO_FINAL, GIGAVERBO):
        if not caminho.is_file():
            print(f"ausente: {caminho}", flush=True)
            return 1
    mod = _carregar_montar()
    relatar_origem(mod)
    print()
    relatar_bpe()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
