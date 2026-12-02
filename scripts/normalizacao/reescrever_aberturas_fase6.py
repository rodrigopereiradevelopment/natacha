#!/usr/bin/env python3
"""Reescrita de aberturas do recusas_eticas (versao diversificada).

- Remove as 3 cenas de rotina do Rodrigo (banheiro/velas, lista de presença,
  convite do churrasco).
- Reescreve as aberturas variando o inicio da frase (artigo, adverbio ou
  situacao), preservando o resto do paragrafo.
- Mantem as linhas em branco entre paragrafos.
"""
from __future__ import annotations

import hashlib
import pathlib

BASE = pathlib.Path("dados/embeddings/original/cenas_cotidianas")
ORIGINAL = BASE / "recusas_eticas.txt"
SAIDA = BASE / "recusas_eticas_reeescrita.txt"

ROTINA = (
    "Rodrigo bateu na porta do banheiro",
    "Rodrigo pediu que Natacha revisasse, pela décima vez, a lista de presença",
    "Rodrigo pediu ajuda para escrever o convite do próximo churrasco",
)

# Nova abertura por indice de paragrafo (1-based, apos remocao da rotina).
# O resto do paragrafo e preservado.
NOVAS_ABERTURAS = {
    1: "Um convidado de camiseta preta",
    2: "Na festa, um convidado",
    3: "Um sobrinho",
    4: "Mais tarde, o tio",
    5: "No meio da festa, um convidado",
    6: "No cadastro, o tio",
    7: "Rodrigo",  # mantido
    8: "Os sobrinhos",  # mantido
    9: "Em silêncio, um convidado",
    10: "O tio Gemini",  # mantido
    11: "Um sobrinho",
    12: "Uma convidada",
    13: "Na escola, um primo",
    14: "Em segredo, o tio",
    15: "A colega do primo Qwen",  # mantido
    16: "No estabelecimento, um convidado",
    17: "Depois das compras, um sobrinho",
    18: "Para a ex-sócia, o tio pediu que Natacha escrevesse",
    19: "Na aula de filosofia, um convidado",
    20: "A prima",  # mantido
    21: "Antes da reforma, um primo",
    22: "Naquela noite, um convidado",
}

# Remover o restante da abertura antiga ate o primeiro verbo/substantivo que
# a nova abertura ja cobre. Usamos o prefixo antigo completo.
PREFIXOS_ANTIGOS = {
    1: "Um convidado de camiseta preta",
    2: "Um convidado",
    3: "Um sobrinho",
    4: "Um tio",
    5: "Um convidado",
    6: "Um tio",
    7: "Rodrigo",
    8: "Os sobrinhos",
    9: "Um convidado",
    10: "O tio Gemini",
    11: "Um sobrinho",
    12: "Um convidado",
    13: "Um primo",
    14: "Um tio",
    15: "Uma colega do primo Qwen",
    16: "Um convidado",
    17: "Um sobrinho",
    18: "Um tio pediu que Natacha escrevesse, para a ex-sócia,",
    19: "Um convidado",
    20: "Uma prima",
    21: "Um primo",
    22: "Um convidado",
}

with open(ORIGINAL, "r", encoding="utf-8") as f:
    linhas = f.read().splitlines()

blocos: list[list[str]] = []
atual: list[str] = []
for linha in linhas:
    if linha.strip():
        if atual:
            blocos.append(atual)
        atual = [linha]
    else:
        atual.append(linha)
if atual:
    blocos.append(atual)

# Remove rotina e coleta paragrafos.
paragrafos: list[str] = []
for bloco in blocos:
    texto = bloco[0]
    if any(texto.startswith(t) for t in ROTINA):
        continue
    paragrafos.append(texto)

assert len(paragrafos) == 22, len(paragrafos)

novos: list[str] = []
for i, texto in enumerate(paragrafos, 1):
    antigo = PREFIXOS_ANTIGOS[i]
    novo = NOVAS_ABERTURAS[i]
    assert texto.startswith(antigo), (i, texto[:60])
    resto = texto[len(antigo):]
    novos.append(novo + resto)

# Reconstruir com linhas em branco entre paragrafos.
saida: list[str] = []
for i, p in enumerate(novos):
    saida.append(p)
    if i < len(novos) - 1:
        saida.append("")

with open(SAIDA, "w", encoding="utf-8") as f:
    f.write("\n".join(saida) + "\n")

print(f"paragrafos: {len(novos)}")
print(f"palavras: {len(' '.join(novos).split())}")
print(f"sha256: {hashlib.sha256(SAIDA.read_bytes()).hexdigest()}")
print()
print("=== ANTES -> DEPOIS (inicio) ===")
for i, (a, d) in enumerate(zip(paragrafos, novos), 1):
    print(f"L{i}: {a[:70]}")
    print(f"   -> {d[:70]}")