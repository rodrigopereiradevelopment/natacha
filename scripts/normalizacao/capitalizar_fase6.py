#!/usr/bin/env python3
"""Capitalizacao de inicio de frase para a fase 6 (somente maiuscula inicial).

Regra estrita:
- Capitaliza apenas a primeira letra de uma frase, quando ela esta em minuscula.
- Inicio de frase = inicio de linha (ignorando espacos e marcadores de fala/citacao
  como "—", "-", "\"", "'", "(", "«") ou logo apos ". ", "! " e "? ".
- Reticencias ("..." e "…") NAO encerram frase: sao pausa dentro da fala/narracao,
  entao o texto depois delas continua em minuscula.
- Nao capitaliza depois de travessao de atribuicao ("? — perguntou"): o travessao
  apos pontuacao final continua em minuscula.
- Nao mexe em nome de arquivo/identificador no inicio da frase (ex.: `arquivo.json`,
  `foo_bar`, `a/b`): a presenca de ".", "/", "_", "@" ou ":" no token bloqueia.
- Nao mexe em termos tecnicos fechados que sao exemplo literal (backprop,
  gradiente, tensor): capitalizar mudaria o significado do exemplo.
- Nao capitaliza depois de abreviaturas conhecidas (sr., sra., dr., dra., etc.).
- Formas canonicas sao aplicadas quando o token e conhecido (json -> JSON,
  c++ -> C++, gpt -> GPT, felix -> Félix, eliza -> ELIZA, raii -> RAII etc.).
- Nao altera linhas vazias; a contagem de linhas nao vazias tem de ser identica.

Uso:
    python3 scripts/normalizacao/capitalizar_fase6.py --teste
    python3 scripts/normalizacao/capitalizar_fase6.py --dry-run
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

# Marcadores que podem abrir uma fala/citacao no inicio da linha.
MARCADORES_INICIO = "—–-\"'“”‘’(«"

# Abreviaturas que, seguidas de ponto, nao encerram frase.
ABREVIATURAS = {
    "sr", "sra", "dr", "dra", "etc", "ex", "fig", "cap", "p", "n", "vol", "ed",
}

# Token minusculo -> forma canonica (nomes da lore, siglas e termos tecnicos).
CANONICO = {
    "natacha": "Natacha",
    "rodrigo": "Rodrigo",
    "felix": "Félix",
    "qwen": "Qwen",
    "mistral": "Mistral",
    "grok": "Grok",
    "gpt": "GPT",
    "gemini": "Gemini",
    "claude": "Claude",
    "turing": "Turing",
    "eliza": "ELIZA",
    "perceptron": "Perceptron",
    "tinyllama": "TinyLlama",
    "cpu": "CPU",
    "gpu": "GPU",
    "ram": "RAM",
    "json": "JSON",
    "arca": "ARCA",
    "sentinel": "Sentinel",
    "editecc": "EditeCC",
    "analytics": "Analytics",
    "raii": "RAII",
    "xor": "XOR",
    "c++": "C++",
}

# Pontuacao final de frase seguida de espaco (com aspas/colchetes de fechamento).
# Ponto só conta isolado: `...` e reticencias ficam de fora.
FIM_FRASE_RE = re.compile(r"(?:(?<!\.)\.(?!\.)|[!?])[\"'”’)\]]*\s+")

# Token a partir de um indice (nao atravessa espaco).
TOKEN_RE = re.compile(r"\S+")

# Caracteres que indicam nome de arquivo/identificador.
CARACTERES_IDENTIFICADOR = set("./\\_@:")

# Termos tecnicos usados como exemplo literal: nao capitalizar.
TERMOS_TECNICOS = {"backprop", "gradiente", "tensor"}


def _token_em(linha: str, inicio: int) -> tuple[str, str] | None:
    """Devolve (token_bruto, nucleo) a partir de `inicio`, ou None."""
    m = TOKEN_RE.match(linha, inicio)
    if not m:
        return None
    bruto = m.group(0)
    nucleo = bruto.rstrip(".,;:!?…\"'”’)]}")
    if not nucleo:
        return None
    return bruto, nucleo


def _capitalizar_token(linha: str, inicio: int) -> tuple[str, str] | None:
    """Capitaliza o token em `inicio`. Devolve (antes, depois) ou None."""
    achado = _token_em(linha, inicio)
    if achado is None:
        return None
    bruto, nucleo = achado

    # Nao mexe em nome de arquivo/identificador.
    if any(c in CARACTERES_IDENTIFICADOR for c in nucleo):
        return None

    # So age se o primeiro caractere for letra minuscula.
    primeiro = nucleo[0]
    if not primeiro.islower():
        return None

    chave = nucleo.lower()

    # Exemplo literal de token: preserva minusculo.
    if chave in TERMOS_TECNICOS:
        return None

    if chave in CANONICO:
        novo = CANONICO[chave]
    else:
        novo = primeiro.upper() + nucleo[1:]

    if novo == nucleo:
        return None

    antes = linha[inicio:inicio + len(nucleo)]
    return antes, novo


def _abreviatura_antes(linha: str, ponto: int) -> bool:
    """True se o ponto em `ponto` fecha uma abreviatura/initial."""
    m = re.search(r"([A-Za-zÀ-ÿ]+)$", linha[:ponto])
    if not m:
        return False
    palavra = m.group(1)
    return len(palavra) == 1 or palavra.lower() in ABREVIATURAS


def pontos_de_inicio(linha: str) -> list[int]:
    """Indices dos primeiros caracteres de frase que devem ser avaliados."""
    pontos: list[int] = []
    n = len(linha)

    # 1) Inicio de linha, pulando espacos e marcadores de fala/citacao.
    i = 0
    while i < n and linha[i] in " \t":
        i += 1
    while i < n and linha[i] in MARCADORES_INICIO:
        i += 1
        while i < n and linha[i] in " \t":
            i += 1
    if i < n and not (linha[i] in ".!?…"):
        pontos.append(i)

    # 2) Depois de pontuacao final seguida de espaco.
    for m in FIM_FRASE_RE.finditer(linha):
        j = m.end()
        while j < n and linha[j] in " \t":
            j += 1
        if j >= n:
            continue

        # Travessao de atribuicao depois da pontuacao: nao capitaliza.
        if linha[j] in "—–-":
            continue

        # Pula aspas/parênteses de abertura.
        while j < n and linha[j] in "\"'“‘(«":
            j += 1
        if j >= n:
            continue

        # Abreviaturas ("Sr. fulano") nao encerram frase.
        if linha[m.start()] == "." and _abreviatura_antes(linha, m.start()):
            continue

        pontos.append(j)

    # Remove duplicados preservando a ordem.
    vistos: set[int] = set()
    unicos: list[int] = []
    for p in pontos:
        if p not in vistos:
            vistos.add(p)
            unicos.append(p)
    return unicos


def capitalizar_linha(linha: str) -> tuple[str, list[tuple[str, str]]]:
    """Capitaliza inicios de frase numa linha. Devolve (nova_linha, mudancas)."""
    mudancas: list[tuple[str, str]] = []
    nova = linha
    # Da direita para a esquerda para os indices nao deslocarem.
    for inicio in sorted(pontos_de_inicio(linha), reverse=True):
        troca = _capitalizar_token(nova, inicio)
        if troca is not None:
            antes, depois = troca
            nova = nova[:inicio] + depois + nova[inicio + len(antes):]
            mudancas.append((antes, depois))
    mudancas.reverse()
    return nova, mudancas


# ---------------------------------------------------------------------------
# Testes
# ---------------------------------------------------------------------------
CASOS = [
    ("inicio de linha", "a casa ficou sem luz.", "A casa ficou sem luz."),
    ("depois de ponto", "ele saiu. o outro ficou.", "Ele saiu. O outro ficou."),
    ("depois de exclamacao", "ele gritou! ninguém ouviu.", "Ele gritou! Ninguém ouviu."),
    ("depois de interrogacao", "ele perguntou? a resposta veio.", "Ele perguntou? A resposta veio."),
    ("reticencias ... nao encerram", "ele parou... depois voltou.",
     "Ele parou... depois voltou."),
    ("reticencias … nao encerram", "ele parou… depois voltou.",
     "Ele parou… depois voltou."),
    ("termo tecnico backprop", 'ele rodou o BPE. "backprop" virou um token.',
     'Ele rodou o BPE. "backprop" virou um token.'),
    ("termo tecnico gradiente/tensor", 'ele viu. "gradiente" e "tensor" ficaram.',
     'Ele viu. "gradiente" e "tensor" ficaram.'),
    ("corpus L360: pausa antes de talvez",
     "Perplexidade 176.7 na LSTM. O que o Transformer daria? Ela estimou. "
     "Com mais parâmetros, mais dados, mais treino... talvez 80? 60?",
     "Perplexidade 176.7 na LSTM. O que o Transformer daria? Ela estimou. "
     "Com mais parâmetros, mais dados, mais treino... talvez 80? 60?"),
    ("corpus L510: pausa antes de tudo",
     "— Obrigado — disse ele. — Pelo... tudo.",
     "— Obrigado — disse ele. — Pelo... tudo."),
    ("c++", "c++ é uma linguagem.", "C++ é uma linguagem."),
    ("json", "json é um formato.", "JSON é um formato."),
    ("arquivo.json", "arquivo.json é o nome do arquivo.", "arquivo.json é o nome do arquivo."),
    ("json no meio", "o formato json é texto.", "O formato json é texto."),
    ("nomes da lore", "natacha chamou. rodrigo veio. felix latiu.",
     "Natacha chamou. Rodrigo veio. Félix latiu."),
    ("sigla gpt", "gpt respondeu. eliza ouviu.", "GPT respondeu. ELIZA ouviu."),
    ("fala com travessao", "— caiu tudo?", "— Caiu tudo?"),
    ("atribuicao apos interrogacao", "— Caiu tudo? — perguntou Rodrigo.",
     "— Caiu tudo? — perguntou Rodrigo."),
    ("linha ja maiuscula", "A casa ficou sem luz.", "A casa ficou sem luz."),
    ("linha vazia", "", ""),
    ("abreviatura", "o sr. rodrigo chegou.", "O sr. rodrigo chegou."),
    ("identificador com barra", "a/b é um caminho.", "a/b é um caminho."),
]


def rodar_testes() -> bool:
    falhas = 0
    for nome, entrada, esperado in CASOS:
        obtido, _ = capitalizar_linha(entrada)
        ok = obtido == esperado
        print(f"[{'OK' if ok else 'FALHOU'}] {nome}")
        if not ok:
            falhas += 1
            print(f"    entrada : {entrada!r}")
            print(f"    esperado: {esperado!r}")
            print(f"    obtido  : {obtido!r}")
    print(f"\n{len(CASOS) - falhas}/{len(CASOS)} testes passaram.")
    return falhas == 0


# ---------------------------------------------------------------------------
# Dry-run / gravacao
# ---------------------------------------------------------------------------
def processar_arquivo(origem: Path, destino: Path, dry_run: bool) -> dict:
    texto = origem.read_text(encoding="utf-8")
    linhas = texto.splitlines(keepends=True)

    linhas_saida: list[str] = []
    mudancas: list[tuple[int, str, str, list[tuple[str, str]]]] = []
    total_trocas = 0

    for num, linha in enumerate(linhas, start=1):
        corpo = linha.rstrip("\n")
        nova, trocas = capitalizar_linha(corpo)
        terminador = "\n" if linha.endswith("\n") else ""
        linhas_saida.append(nova + terminador)
        if nova != corpo:
            mudancas.append((num, corpo, nova, trocas))
            total_trocas += len(trocas)

    texto_saida = "".join(linhas_saida)
    if texto.endswith("\n") and not texto_saida.endswith("\n"):
        texto_saida += "\n"

    nao_vazias_ent = sum(1 for l in texto.splitlines() if l.strip())
    nao_vazias_sai = sum(1 for l in texto_saida.splitlines() if l.strip())

    resultado = {
        "arquivo": origem.name,
        "nao_vazias_entrada": nao_vazias_ent,
        "nao_vazias_saida": nao_vazias_sai,
        "mudancas": mudancas,
        "total_trocas": total_trocas,
        "texto_saida": texto_saida,
        "destino": destino,
        "ok": nao_vazias_ent == nao_vazias_sai,
    }

    if not dry_run and resultado["ok"]:
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto_saida, encoding="utf-8")

    return resultado


APROVADOS = [
    "casa_e_rotina",
    "emocional_e_ciencia",
    "eventos_e_aprendizado",
    "festa_junina",
    "natal",
    "noite_da_leitura",
    "noite_de_musica",
    "trabalho_e_projetos",
    "aniversario_primeiro_neoronio",
    "almoco_domingo",
    "secao_pipoca",
    "corpus_original",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capitalizacao de inicio de frase da fase 6 (somente maiuscula inicial)."
    )
    parser.add_argument("--teste", action="store_true", help="Roda os casos de teste e sai.")
    parser.add_argument("--dry-run", action="store_true", help="Mostra sem gravar.")
    parser.add_argument(
        "--origem",
        type=Path,
        default=Path("dados/embeddings/acentuado/fase6"),
        help="Fonte padrao: acentuado/fase6 (ja tem a acentuacao aprovada).",
    )
    parser.add_argument(
        "--destino", type=Path, default=Path("dados/embeddings/acentuado/fase6")
    )
    parser.add_argument("--limite", type=int, default=20, help="Mudancas exibidas por arquivo.")
    args = parser.parse_args()

    if args.teste:
        raise SystemExit(0 if rodar_testes() else 1)

    if not args.dry_run:
        raise SystemExit("Esta etapa so roda em --dry-run; gravacao bloqueada de proposito.")

    total_geral = 0
    for nome in APROVADOS:
        origem = args.origem / f"{nome}.txt"
        destino = args.destino / f"{nome}.txt"
        if not origem.exists():
            raise SystemExit(f"Origem nao existe: {origem}")

        resultado = processar_arquivo(origem, destino, dry_run=True)
        total_geral += resultado["total_trocas"]

        print(f"\n=== {resultado['arquivo']} ===")
        print(f"  linhas nao vazias entrada: {resultado['nao_vazias_entrada']}")
        print(f"  linhas nao vazias saida  : {resultado['nao_vazias_saida']}")
        print(f"  contagem confere         : {'SIM' if resultado['ok'] else 'NAO'}")
        print(f"  linhas alteradas         : {len(resultado['mudancas'])}")
        print(f"  trocas de maiuscula      : {resultado['total_trocas']}")

        for num, antes, depois, trocas in resultado["mudancas"][: args.limite]:
            print(f"  L{num} antes : {antes}")
            print(f"  L{num} depois: {depois}")
            print(f"       pares : {', '.join(f'{a}->{b}' for a, b in trocas)}")

    print(f"\nTOTAL GERAL de trocas: {total_geral}")


if __name__ == "__main__":
    main()
