#!/usr/bin/env python3
"""Limpeza mínima da fase 6: apenas acentos e maiúsculas de nomes da lore.

Regras estritas:
- Lista fechada de substituições de acento, com fronteira de palavra.
  Nao inclui: e->é, esta, tem, da, para, ate, porque.
- Maiúsculas apenas para nomes da lore ja combinados:
  Natacha, Félix, Rodrigo, CPU, GPU, RAM, JSON, ARCA, Sentinel, EditeCC, Analytics.
  Cuidado: ".json" (nome de arquivo) NAO vira ".JSON".
- Nao usa language_tool_python nem capitalizacao de inicio de frase.
- Linhas vazias sao preservadas na saída; so entram na contagem as nao vazias.
- Falha se a contagem de linhas nao vazias de saída diferir da de entrada, em qualquer arquivo.

Uso (previa, sem gravar):
    python3 scripts/normalizacao/limpar_fase6_minimo.py ORIGEM DESTINO --dry-run

Uso (grava de verdade):
    python3 scripts/normalizacao/limpar_fase6_minimo.py ORIGEM DESTINO
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Lista fechada: palavras sem acento -> com acento (fronteira de palavra).
# ---------------------------------------------------------------------------
ACENTOS = [
    ("nao", "não"),
    ("voce", "você"),
    ("sao", "são"),
    ("estao", "estão"),
    ("tambem", "também"),
    ("porao", "porão"),
    ("cafe", "café"),
    ("comodo", "cômodo"),
    ("comodos", "cômodos"),
    ("logica", "lógica"),
    ("memoria", "memória"),
    ("sotao", "sótão"),
    ("quantico", "quântico"),
    ("epocas", "épocas"),
]

# Nomes da lore: lowercase -> forma correta (maiúsculas/acentos já definidos).
NOMES_LORE = [
    ("natacha", "Natacha"),
    ("felix", "Félix"),
    ("rodrigo", "Rodrigo"),
    ("cpu", "CPU"),
    ("gpu", "GPU"),
    ("ram", "RAM"),
    ("arca", "ARCA"),
    ("sentinel", "Sentinel"),
    ("editecc", "EditeCC"),
    ("analytics", "Analytics"),
]

# JSON precisa de lookbehind para não casar em ".json" (extensão de arquivo).
JSON_RE = re.compile(r"(?<!\.)\bjson\b", re.IGNORECASE)


def compila_regex(palavra: str) -> re.Pattern:
    return re.compile(rf"\b{re.escape(palavra)}\b", re.IGNORECASE)


ACENTO_RES = [(compila_regex(errada), certa) for errada, certa in ACENTOS]
NOME_RES = [(compila_regex(errada), certa) for errada, certa in NOMES_LORE]


def limpar_linha(linha: str, contador: dict) -> str:
    """Aplica substituições de acento e nomes da lore numa linha."""
    resultado = linha

    # 1) Substituicoes de acento: so troca se a palavra encontrada nao for
    #    ja a forma correta (evita dupla troca em "não" -> "não").
    for regex, certa in ACENTO_RES:
        def trocar(m):
            achada = m.group(0)
            if achada == certa:
                return achada  # ja está correta
            # Preserva maiuscula inicial se a original tinha.
            if achada[0].isupper():
                substituta = certa.capitalize()
            else:
                substituta = certa
            contador[achada.lower()] = contador.get(achada.lower(), 0) + 1
            return substituta

        resultado = regex.sub(trocar, resultado)

    # 2) Nomes da lore: troca apenas a forma totalmente lowercase.
    for regex, certa in NOME_RES:
        def trocar_nome(m):
            achada = m.group(0)
            if achada == certa:
                return achada  # ja está correta
            contador[achada.lower()] = contador.get(achada.lower(), 0) + 1
            return certa

        resultado = regex.sub(trocar_nome, resultado)

    # 3) JSON especial: so troca "json" (lowercase) por "JSON", fora de ".json".
    def trocar_json(m):
        achada = m.group(0)
        if achada == "JSON":
            return achada  # ja está correta, não conta nem muda
        contador["json"] = contador.get("json", 0) + 1
        return "JSON"

    resultado = JSON_RE.sub(trocar_json, resultado)

    return resultado


def processar_arquivo(origem: Path, destino: Path, dry_run: bool) -> dict:
    texto = origem.read_text(encoding="utf-8", errors="replace")
    linhas = texto.splitlines(keepends=True)

    contador: dict[str, int] = {}
    linhas_saida: list[str] = []
    mudancas: list[tuple[int, str, str]] = []  # (numero_linha, antes, depois)

    for idx, linha in enumerate(linhas, start=1):
        nova = limpar_linha(linha, contador)
        linhas_saida.append(nova)
        if nova != linha:
            mudancas.append((idx, linha.rstrip("\n"), nova.rstrip("\n")))

    texto_saida = "".join(linhas_saida)

    # Garante que termina com newline se a entrada terminava.
    if texto.endswith("\n") and not texto_saida.endswith("\n"):
        texto_saida += "\n"

    # Contagem de linhas nao vazias: entrada vs saída.
    nao_vazias_ent = sum(1 for l in texto.splitlines() if l.strip())
    nao_vazias_sai = sum(1 for l in texto_saida.splitlines() if l.strip())

    resultado = {
        "arquivo": origem.name,
        "nao_vazias_entrada": nao_vazias_ent,
        "nao_vazias_saida": nao_vazias_sai,
        "contador": contador,
        "mudancas": mudancas,
        "texto_saida": texto_saida if not dry_run else None,
        "destino": destino,
        "ok": nao_vazias_ent == nao_vazias_sai,
    }

    if not dry_run and resultado["ok"]:
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto_saida, encoding="utf-8")

    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Limpeza mínima da fase 6: apenas acentos e nomes da lore."
    )
    parser.add_argument("origem", type=Path)
    parser.add_argument("destino", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas mostra o que faria, sem gravar saída.",
    )
    args = parser.parse_args()

    if not args.origem.exists():
        raise SystemExit(f"Origem não existe: {args.origem}")

    resultado = processar_arquivo(args.origem, args.destino, dry_run=args.dry_run)

    print(f"Arquivo: {resultado['arquivo']}")
    print(f"  Linhas nao vazias entrada : {resultado['nao_vazias_entrada']}")
    print(f"  Linhas nao vazias saída   : {resultado['nao_vazias_saida']}")
    print(f"  Contagem confere          : {'SIM' if resultado['ok'] else 'NAO'}")
    print(f"  Modo                      : {'dry-run (sem gravar)' if args.dry_run else 'grava'}")

    if resultado["contador"]:
        print("  Palavras substituídas (frequência):")
        for palavra, freq in sorted(resultado["contador"].items(), key=lambda x: -x[1]):
            print(f"    {palavra}: {freq}")
    else:
        print("  Nenhuma substituição realizada.")

    if resultado["mudancas"]:
        print(f"  Mudanças totais: {len(resultado['mudancas'])}")
        print("  Primeiras 20 mudanças (linha: antes => depois):")
        for num, antes, depois in resultado["mudancas"][:20]:
            print(f"    L{num}: {antes!r} => {depois!r}")
    else:
        print("  Sem mudanças de texto.")

    if not args.dry_run and not resultado["ok"]:
        raise SystemExit(
            f"FALHA: contagem de linhas não vazias divergente em {args.origem.name} "
            f"({resultado['nao_vazias_entrada']} vs {resultado['nao_vazias_saida']})"
        )


if __name__ == "__main__":
    main()