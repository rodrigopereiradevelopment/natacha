#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera src/embeddings/nfkc_tabela.hpp a partir do unicodedata do Python.

Tabelas:
  - map:  codepoint -> NFKC(codepoint) em UTF-8 (so quando muda)
  - ccc:  codepoint -> canonical combining class (so != 0)
  - comp: (a, b) -> codepoint composto (decomposicoes canonicas de 2 partes)

O normalizador em src/embeddings/nfkc.hpp aplica map, ordena por ccc e
compõe, reproduzindo NFKC. U+FFFD e controles sao tratados a parte para
bater com o nmt_nfkc do sentencepiece.
"""
import json
import unicodedata
from pathlib import Path

MAX = 0x110000
OVERRIDES = Path("scripts/dados/nfkc_overrides.json")
COMP_EXCL = Path("scripts/dados/nfkc_comp_excl.json")


def c_escape(s: str) -> str:
    b = s.encode("utf-8")
    return '"' + "".join("\\x%02X" % x for x in b) + '"'


def main():
    mapa, ccc, comp = [], [], []
    for cp in range(MAX):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        n = unicodedata.normalize("NFKC", ch)
        if n != ch:
            mapa.append((cp, n))
        c = unicodedata.combining(ch)
        if c:
            ccc.append((cp, c))
        d = unicodedata.decomposition(ch)
        if d and not d.startswith("<"):
            parts = d.split()
            if len(parts) == 2:
                par = "".join(chr(int(x, 16)) for x in parts)
                # Respeita as exclusoes de composicao do Unicode: pares que o
                # NFC padrao nao recompõe (ex.: U+FB35) ficam de fora.
                if unicodedata.normalize("NFC", par) == ch:
                    comp.append((int(parts[0], 16), int(parts[1], 16), cp))

    mapa.sort()
    ccc.sort()
    # O sentencepiece nao aplica 261 das composicoes canonicas (ver
    # varre_comp_sp.py). Filtramos kComp para reproduzir o nmt_nfkc.
    excl = set()
    if COMP_EXCL.exists():
        dados = json.loads(COMP_EXCL.read_text(encoding="utf-8"))
        for a, bs in dados.items():
            for b in bs:
                excl.add((int(a, 16), int(b, 16)))
    comp = [(a, b, c) for a, b, c in comp if (a, b) not in excl]

    comp.sort(key=lambda t: (t[0], t[1]))

    # Excecoes do nmt_nfkc do sentencepiece (ver varre_nfkc_sp.py). Aplicadas
    # antes da tabela de NFKC, pois vencem o mapeamento padrao.
    over = []
    if OVERRIDES.exists():
        dados = json.loads(OVERRIDES.read_text(encoding="utf-8"))
        over = sorted((int(k, 16), v) for k, v in dados.items())

    out = []
    out.append("// GERADO por scripts/dados/gerar_nfkc_header.py -- nao editar.")
    out.append("// Fonte: unicodedata do Python (%s)." % unicodedata.unidata_version)
    out.append("#pragma once")
    out.append("#include <cstddef>")
    out.append("#include <cstdint>")
    out.append("")
    out.append("namespace natacha {")
    out.append("namespace nfkc_tab {")
    out.append("")
    out.append("struct MapEntry { std::uint32_t cp; const char* repl; };")
    out.append("static const MapEntry kOverride[] = {")
    for cp, s in over:
        out.append("    {0x%04X, %s}," % (cp, c_escape(s)))
    out.append("};")
    out.append("static const std::size_t kOverrideSize = "
               "sizeof(kOverride) / sizeof(kOverride[0]);")
    out.append("")
    out.append("static const MapEntry kMap[] = {")
    for cp, s in mapa:
        out.append("    {0x%04X, %s}," % (cp, c_escape(s)))
    out.append("};")
    out.append("static const std::size_t kMapSize = sizeof(kMap) / sizeof(kMap[0]);")
    out.append("")
    out.append("struct CccEntry { std::uint32_t cp; std::uint8_t ccc; };")
    out.append("static const CccEntry kCcc[] = {")
    for cp, c in ccc:
        out.append("    {0x%04X, %d}," % (cp, c))
    out.append("};")
    out.append("static const std::size_t kCccSize = sizeof(kCcc) / sizeof(kCcc[0]);")
    out.append("")
    out.append("struct CompEntry { std::uint32_t a; std::uint32_t b; std::uint32_t c; };")
    out.append("static const CompEntry kComp[] = {")
    for a, b, c in comp:
        out.append("    {0x%04X, 0x%04X, 0x%04X}," % (a, b, c))
    out.append("};")
    out.append("static const std::size_t kCompSize = sizeof(kComp) / sizeof(kComp[0]);")
    out.append("")
    out.append("}  // namespace nfkc_tab")
    out.append("}  // namespace natacha")
    out.append("")

    path = Path("src/embeddings/nfkc_tabela.hpp")
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"{path}: map={len(mapa)} ccc={len(ccc)} comp={len(comp)} "
          f"{path.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
