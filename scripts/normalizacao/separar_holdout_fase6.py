#!/usr/bin/env python3
"""Separacao deterministica do holdout de 10% da fase 6.

Regra:
- unidade = paragrafo (linha nao vazia);
- hash = sha256(seed + nome do arquivo + texto normalizado);
- 10% por arquivo, arredondado para o inteiro mais proximo;
- dentro de cada arquivo, alocacao proporcional entre dialogo estrito e
  narracao, com no minimo 1 paragrafo por celula nao vazia;
- selecao pelos menores hashes de cada celula.

Entradas: 12 arquivos de dados/embeddings/acentuado/fase6/ + churrasco em
dados/embeddings/rascunho/fase6/ + recusas_eticas_reeescrita.txt.
Saidas: dados/embeddings/holdout/fase6/{treino.txt,holdout.txt,selecao.tsv,resumo.txt}.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

SEED = "natacha-fase6-holdout-v1"
FRACAO = Fraction(1, 10)

BASE_ACENTUADO = Path("dados/embeddings/acentuado/fase6")
CHURRASCO = Path("dados/embeddings/rascunho/fase6/churrasco_familia.txt")
RECUSAS = Path(
    "dados/embeddings/original/cenas_cotidianas/recusas_eticas_reeescrita.txt"
)
SAIDA = Path("dados/embeddings/holdout/fase6")

MODOS = ("dialogo", "narrativa")


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFC", texto)
    return " ".join(texto.split())


def chave(nome_arquivo: str, texto: str) -> str:
    base = f"{SEED}\n{nome_arquivo}\n{normalizar(texto)}\n"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()


def modo_da_linha(linha: str) -> str:
    return "dialogo" if linha.lstrip()[:1] in "—–-\"" else "narrativa"


def cota_do_arquivo(n: int) -> int:
    # 10% arredondado para o inteiro mais proximo (half-up).
    return int(n * FRACAO + Fraction(1, 2))


def alocar(tamanhos: dict[str, int], total: int) -> dict[str, int]:
    """Aloca `total` entre as celulas, proporcional ao tamanho, minimo 1."""
    n = sum(tamanhos.values())
    ideal = {modo: Fraction(total * tam, n) for modo, tam in tamanhos.items()}
    base = {modo: int(ideal[modo]) for modo in ideal}  # floor

    if total >= len(tamanhos):
        for modo, tam in tamanhos.items():
            if tam > 0 and base[modo] == 0:
                base[modo] = 1

    while sum(base.values()) > total:
        candidatos = [m for m in base if base[m] > 1]
        if not candidatos:
            break
        modo = max(candidatos, key=lambda m: (base[m], -ideal[m], m))
        base[modo] -= 1

    while sum(base.values()) < total:
        candidatos = [m for m in base if base[m] < tamanhos[m]]
        if not candidatos:
            break
        modo = max(
            candidatos,
            key=lambda m: (ideal[m] - base[m], tamanhos[m], m),
        )
        base[modo] += 1

    return base


def sha256_arquivo(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def main() -> None:
    arquivos = sorted(BASE_ACENTUADO.glob("*.txt")) + [CHURRASCO, RECUSAS]
    if len(arquivos) != 14:
        raise SystemExit(f"esperados 14 arquivos, encontrados {len(arquivos)}")

    SAIDA.mkdir(parents=True, exist_ok=True)

    registros: list[dict] = []
    por_arquivo: dict[str, list[dict]] = defaultdict(list)

    for arquivo in arquivos:
        linhas = [
            linha
            for linha in arquivo.read_text(encoding="utf-8").splitlines()
            if linha.strip()
        ]
        for numero, linha in enumerate(linhas, 1):
            registros.append(
                {
                    "arquivo": arquivo.name,
                    "caminho": str(arquivo),
                    "linha": numero,
                    "texto": linha,
                    "modo": modo_da_linha(linha),
                    "palavras": len(linha.split()),
                    "hash": chave(arquivo.name, linha),
                }
            )
        por_arquivo[arquivo.name] = [
            r for r in registros if r["arquivo"] == arquivo.name
        ]

    selecionados: set[tuple[str, int]] = set()
    cotas: dict[str, dict[str, int]] = {}

    for nome in sorted(por_arquivo):
        itens = por_arquivo[nome]
        total = cota_do_arquivo(len(itens))
        celulas: dict[str, list[dict]] = {modo: [] for modo in MODOS}
        for item in itens:
            celulas[item["modo"]].append(item)
        tamanhos = {modo: len(celulas[modo]) for modo in MODOS if celulas[modo]}
        alocacao = alocar(tamanhos, total)

        for modo, quantidade in alocacao.items():
            if quantidade <= 0:
                continue
            ordenados = sorted(celulas[modo], key=lambda r: r["hash"])
            for item in ordenados[:quantidade]:
                selecionados.add((item["arquivo"], item["linha"]))

        cotas[nome] = alocacao

    for item in registros:
        item["split"] = (
            "holdout" if (item["arquivo"], item["linha"]) in selecionados else "treino"
        )

    holdout = [r for r in registros if r["split"] == "holdout"]
    treino = [r for r in registros if r["split"] == "treino"]

    # Conferencias.
    assert len(holdout) + len(treino) == len(registros)
    assert not ({r["hash"] for r in holdout} & {r["hash"] for r in treino})
    assert all(r["split"] in {"treino", "holdout"} for r in registros)

    (SAIDA / "holdout.txt").write_text(
        "\n\n".join(r["texto"] for r in holdout) + "\n", encoding="utf-8"
    )
    (SAIDA / "treino.txt").write_text(
        "\n\n".join(r["texto"] for r in treino) + "\n", encoding="utf-8"
    )

    with (SAIDA / "selecao.tsv").open("w", encoding="utf-8") as fh:
        fh.write("arquivo\tlinha\tmodo\tpalavras\tsha256\tsplit\n")
        for r in registros:
            fh.write(
                f"{r['arquivo']}\t{r['linha']}\t{r['modo']}\t{r['palavras']}\t"
                f"{r['hash']}\t{r['split']}\n"
            )

    total_palavras = sum(r["palavras"] for r in registros)
    holdout_palavras = sum(r["palavras"] for r in holdout)
    treino_palavras = sum(r["palavras"] for r in treino)

    def contagem_modo(itens: list[dict]) -> Counter:
        return Counter(r["modo"] for r in itens)

    modos_holdout = contagem_modo(holdout)
    modos_treino = contagem_modo(treino)

    resumo = [
        f"seed: {SEED}",
        f"fracao: 10% por arquivo (arredondamento half-up)",
        f"total: {len(registros)} paragrafos / {total_palavras} palavras",
        f"holdout: {len(holdout)} paragrafos / {holdout_palavras} palavras "
        f"({100 * holdout_palavras / total_palavras:.2f}% das palavras)",
        f"treino: {len(treino)} paragrafos / {treino_palavras} palavras "
        f"({100 * treino_palavras / total_palavras:.2f}% das palavras)",
        f"holdout por modo: dialogo={modos_holdout['dialogo']} "
        f"narracao={modos_holdout['narrativa']}",
        f"treino por modo: dialogo={modos_treino['dialogo']} "
        f"narracao={modos_treino['narrativa']}",
        "",
        "cotas por arquivo:",
    ]
    for nome in sorted(cotas):
        resumo.append(
            f"  {nome}: dialogo={cotas[nome].get('dialogo', 0)} "
            f"narracao={cotas[nome].get('narrativa', 0)}"
        )
    resumo += [
        "",
        f"sha256 holdout.txt: {sha256_arquivo(SAIDA / 'holdout.txt')}",
        f"sha256 treino.txt: {sha256_arquivo(SAIDA / 'treino.txt')}",
        f"sha256 selecao.tsv: {sha256_arquivo(SAIDA / 'selecao.tsv')}",
    ]
    (SAIDA / "resumo.txt").write_text("\n".join(resumo) + "\n", encoding="utf-8")
    print("\n".join(resumo))


if __name__ == "__main__":
    main()
