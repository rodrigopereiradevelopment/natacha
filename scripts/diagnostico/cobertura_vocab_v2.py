#!/usr/bin/env python3
"""Cobertura do vocab BPE sobre um texto, com a convenção de SUFIXO. Leitura apenas.

Cópia adaptada de ``cobertura_vocab.py`` (o original não é alterado).

Tokenização igual a ``BPETokenizer::encode`` em
``src/embeddings/main_train_eigen.cpp``:

- separa palavras por whitespace (espaço, tab, newline, vertical tab,
  form feed, carriage return);
- cada palavra recebe ``▁`` (U+2581) como SUFIXO;
- greedy longest match, comparando em bytes UTF-8;
- se nenhum prefixo existir, consome um caractere UTF-8 completo;
- só emite ``unk`` se o próprio caractere não estiver no vocab.

Classes, nesta ordem:

  (a) peça exata sem ``▁`` no fim: o primeiro token do greedy é a própria
      palavra (sem o marcador);
  (b) palavra+``▁`` existe: o primeiro token é a palavra inteira já com o
      marcador (a palavra fecha em uma única peça);
  (c) fallback por caractere: nenhum unk, mas a palavra não fecha em uma
      única peça — foi decomposta em subpeças/caracteres;
  (d) unk real: pelo menos um caractere não existe no vocab.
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


def _utf8_char_len(first_byte: int) -> int:
    if first_byte < 0x80:
        return 1
    if (first_byte & 0xE0) == 0xC0:
        return 2
    if (first_byte & 0xF0) == 0xE0:
        return 3
    if (first_byte & 0xF8) == 0xF0:
        return 4
    return 1


class Greedy:
    """Greedy longest match em bytes, espelhando o encode de produção."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab_bytes: dict[bytes, int] = {
            token.encode("utf-8"): ident for token, ident in vocab.items()
        }
        self.max_token_len = max(
            (len(token) for token in self.vocab_bytes), default=0
        )

    def encode_word(self, palavra: str) -> list[bytes]:
        dados = (palavra + MARCA).encode("utf-8")
        saida: list[bytes] = []
        pos = 0
        n = len(dados)
        while pos < n:
            max_len = min(n - pos, self.max_token_len)
            casou = False
            for tam in range(max_len, 0, -1):
                pedaco = dados[pos : pos + tam]
                if pedaco in self.vocab_bytes:
                    saida.append(pedaco)
                    pos += tam
                    casou = True
                    break
            if casou:
                continue
            tam = _utf8_char_len(dados[pos])
            if tam > n - pos:
                tam = n - pos
            saida.append(dados[pos : pos + tam])
            pos += tam
        return saida

    def classificar(self, palavra: str) -> tuple[str, list[bytes]]:
        tokens = self.encode_word(palavra)
        palavra_b = palavra.encode("utf-8")
        com_marca_b = (palavra + MARCA).encode("utf-8")

        if any(token not in self.vocab_bytes for token in tokens):
            return "d", tokens
        if tokens and tokens[0] == palavra_b:
            return "a", tokens
        if tokens and tokens[0] == com_marca_b:
            return "b", tokens
        return "c", tokens


def classificar(palavras: list[str], greedy: Greedy) -> dict[str, object]:
    contagem = {"a": 0, "b": 0, "c": 0, "d": 0}
    exemplos: dict[str, list[str]] = {"a": [], "b": [], "c": [], "d": []}
    vistos: dict[str, set[str]] = {"a": set(), "b": set(), "c": set(), "d": set()}

    for palavra in palavras:
        classe, _ = greedy.classificar(palavra)
        contagem[classe] += 1
        if palavra not in vistos[classe] and len(exemplos[classe]) < MAX_EXEMPLOS:
            vistos[classe].add(palavra)
            exemplos[classe].append(palavra)

    return {"contagem": contagem, "exemplos": exemplos}


def fracao(parte: int, total: int) -> str:
    if total == 0:
        return "0"
    return f"{parte / total:.6f}"


def relatar(caminho_texto: Path, total: int, r: dict[str, object]) -> None:
    contagem = r["contagem"]
    exemplos = r["exemplos"]
    assert isinstance(contagem, dict)
    assert isinstance(exemplos, dict)

    rotulos = {
        "a": "(a) peça exata sem ▁ no fim",
        "b": "(b) palavra+▁ existe",
        "c": "(c) fallback por caractere",
        "d": "(d) unk real",
    }

    print(f"arquivo: {caminho_texto}")
    print(f"total de palavras: {total}")
    for chave in ("a", "b", "c", "d"):
        n = int(contagem[chave])
        print(f"{rotulos[chave]}: {n} ({fracao(n, total)})")
    for chave in ("a", "b", "c", "d"):
        print(f"{rotulos[chave]} — exemplos:")
        for exemplo in exemplos[chave]:
            print(f"  {exemplo}")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(
            "uso: python3 scripts/diagnostico/cobertura_vocab_v2.py <arquivo.txt>",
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
    greedy = Greedy(vocab)
    texto = caminho_texto.read_text(encoding="utf-8")
    palavras = tokenizar(texto)
    relatar(caminho_texto, len(palavras), classificar(palavras, greedy))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
