#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audita boilerplate e duplicacao em um corpus de treino (streaming).

Mede, sem carregar o arquivo inteiro na RAM:

  - taxa de linhas com marcadores de boilerplate web (menu, cookies,
    "leia mais", "todos os direitos reservados", ...);
  - taxa de caracteres nas linhas marcadas;
  - taxa de linhas duplicadas exatas (hash de 64 bits);
  - distribuicao de tamanho de linha.

Critério do projeto: boilerplate < 5% das linhas. Sai com codigo 1 se passar.

Uso:
  python3 scripts/dados/auditar_boilerplate.py \
      --arquivo dados/corpus_mix/mix_treino.txt \
      --saida dados/corpus_mix/mix_treino.auditoria.json \
      --max-boilerplate 0.05
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Marcadores fortes: sozinhos ja indicam boilerplate de pagina web.
FORTES = [
    r"pol[ií]tica de privacidade",
    r"todos os direitos reservados",
    r"leia mais",
    r"clique aqui",
    r"assine (a )?(nossa )?newsletter",
    r"fa[cç]a (o )?login",
    r"voltar ao topo",
    r"compartilhe (esta|essa)",
    r"aceitar (todos os )?cookies",
    r"termos de uso",
    r"aviso legal",
]
# Marcadores fracos: contam apenas combinados (>= 2 na mesma linha).
FRACOS = [
    r"\bcookies?\b",
    r"\bpublicidade\b",
    r"\bmenu\b",
    r"\brss\b",
    r"\bassine\b",
    r"\bnewsletter\b",
    r"\blogin\b",
    r"\bcadastre-se\b",
    r"\bcompartilhar\b",
    r"\bimprimir\b",
]

RE_FORTE = re.compile("|".join(FORTES), re.IGNORECASE)
RE_FRACO = re.compile("|".join(FRACOS), re.IGNORECASE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arquivo", type=Path, required=True)
    ap.add_argument("--saida", type=Path, default=None)
    ap.add_argument("--max-boilerplate", type=float, default=0.05)
    ap.add_argument("--exemplos", type=int, default=5)
    ap.add_argument("--limite-linhas", type=int, default=0,
                    help="0 = arquivo inteiro")
    args = ap.parse_args()

    linhas = chars = 0
    boiler_linhas = boiler_chars = 0
    duplicadas = 0
    min_len = 10 ** 18
    max_len = 0
    soma_len = 0
    vistos: set[int] = set()
    exemplos: list[str] = []
    contagem_forte: dict[str, int] = {}

    with open(args.arquivo, encoding="utf-8", errors="replace") as f:
        for linha in f:
            linhas += 1
            if args.limite_linhas and linhas > args.limite_linhas:
                linhas -= 1
                break
            n = len(linha)
            chars += n
            soma_len += n
            min_len = min(min_len, n)
            max_len = max(max_len, n)

            h = hash(linha)
            if h in vistos:
                duplicadas += 1
            elif len(vistos) < 40_000_000:
                vistos.add(h)

            mf = RE_FORTE.search(linha)
            fracos = len(set(RE_FRACO.findall(linha)))
            if mf or fracos >= 2:
                boiler_linhas += 1
                boiler_chars += n
                if mf:
                    chave = mf.group(0).lower()
                    contagem_forte[chave] = contagem_forte.get(chave, 0) + 1
                if len(exemplos) < args.exemplos:
                    exemplos.append(linha.strip()[:220])

    taxa = boiler_linhas / max(1, linhas)
    rel = {
        "arquivo": str(args.arquivo),
        "bytes": chars,
        "linhas": linhas,
        "linhas_boilerplate": boiler_linhas,
        "taxa_boilerplate": taxa,
        "taxa_boilerplate_chars": boiler_chars / max(1, chars),
        "linhas_duplicadas": duplicadas,
        "taxa_duplicadas": duplicadas / max(1, linhas),
        "tamanho_linha": {"min": min_len if linhas else 0,
                          "max": max_len,
                          "media": soma_len / max(1, linhas)},
        "marcadores_fortes": dict(sorted(contagem_forte.items(),
                                        key=lambda kv: -kv[1])[:15]),
        "exemplos": exemplos,
        "limite": args.max_boilerplate,
        "passou": taxa < args.max_boilerplate,
    }
    texto = json.dumps(rel, ensure_ascii=False, indent=2)
    print(texto)
    if args.saida:
        args.saida.write_text(texto + "\n", encoding="utf-8")
    if not rel["passou"]:
        print(f"\nFALHOU: boilerplate {taxa*100:.2f}% >= "
              f"{args.max_boilerplate*100:.0f}%", file=sys.stderr)
        return 1
    print(f"\nOK: boilerplate {taxa*100:.2f}% < "
          f"{args.max_boilerplate*100:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
