#!/usr/bin/env python3
# scripts/dados/limpar_boilerplate_5b.py
"""Limpeza de boilerplate para o corpus de 5B (Madras1/corpus-ptbr-v1).

Lê cada ``dados/corpus_5b/parte_XX.txt`` e grava
``dados/corpus_5b_limpo/parte_XX_limpa.txt``.

Regras (conforme briefing):
  1. Aplica a lista de marcadores de UI ("Leia mais", "Próxima Notícia",
     "Clique e Leia", "Compartilhe", "Publicidade", "Menu", etc.).
  2. Descarta linhas com menos de 10 palavras.
  3. Descarta linhas com excesso de símbolos (>20% de caracteres não
     alfanuméricos/espaços).
  4. Reaproveita o trimmer conservador de ``limpar_boilerplate_1b.py`` para
     remover menus, CTAs, rodapés e templates preservando a prosa.

Uso:
  # limpar todos os parte_XX.txt (rode depois que a extração terminar)
  python3 scripts/dados/limpar_boilerplate_5b.py

  # limpar um arquivo específico
  python3 scripts/dados/limpar_boilerplate_5b.py --arquivo dados/corpus_5b/parte_01.txt

  # conferir sem gravar (amostra de 100k linhas)
  python3 scripts/dados/limpar_boilerplate_5b.py --arquivo dados/corpus_5b/parte_01.txt --amostra 100000 --preview
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# BASE: reaproveita o trimmer conservador já existente
# ---------------------------------------------------------------------------
_BASE_PATH = Path(__file__).with_name("limpar_boilerplate_1b.py")
if not _BASE_PATH.exists():
    print(f"ERRO: base não encontrada: {_BASE_PATH}", file=sys.stderr)
    raise SystemExit(1)

_spec = importlib.util.spec_from_file_location("limpar_boilerplate_1b", _BASE_PATH)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

# ---------------------------------------------------------------------------
# REGRAS DO BRIEFING
# ---------------------------------------------------------------------------
MIN_PALAVRAS = 10
MAX_FRACAO_SIMBOLOS = 0.20

# Marcadores de UI extras (além dos já cobertos pelo script base).
UI_EXTRA = re.compile(
    r"\b(?:pr[oó]xima not[ií]cia|not[ií]cia anterior|clique e leia|"
    r"leia a [ií]ntegra|leia tudo sobre|publicidade|compartilhe|"
    r"compartilhar|leia mais|menu)\b",
    re.IGNORECASE,
)
RE_ESPACOS = re.compile(r"\s+")


def excesso_simbolos(linha: str) -> bool:
    """True se mais de 20% dos caracteres forem símbolos (não alnum/espaço)."""
    if not linha:
        return True
    simbolos = sum(1 for c in linha if not c.isalnum() and not c.isspace())
    return (simbolos / len(linha)) > MAX_FRACAO_SIMBOLOS


def limpar_linha(linha: str, contadores: Counter) -> str | None:
    """Retorna a linha limpa, ou None se ela deve ser descartada."""
    t = linha.strip()
    if not t:
        contadores["descartada_vazia"] += 1
        return None

    # 1. marcadores de UI do briefing (sempre, mesmo em linhas curtas)
    t2 = UI_EXTRA.sub(" ", t)
    t2 = RE_ESPACOS.sub(" ", t2).strip()
    if t2 != t:
        contadores["ui_marker_removido"] += 1
        t = t2
        if not t:
            contadores["descartada_so_ui"] += 1
            return None

    # 2. trimmer conservador (só atua em linhas com >60 palavras)
    if len(t.split()) > _base.LIMITE_CURTA:
        t, descartar = _base.aparar_linha(t, contadores)
        if descartar:
            return None
        t = t.strip()

    # 3. regras de comprimento e símbolos
    if len(t.split()) < MIN_PALAVRAS:
        contadores["descartada_curta"] += 1
        return None
    if excesso_simbolos(t):
        contadores["descartada_simbolos"] += 1
        return None

    contadores["mantida"] += 1
    return t


def processar_arquivo(
    entrada: Path,
    saida: Path,
    contadores: Counter,
    amostra: int = 0,
    preview: bool = False,
) -> dict:
    if not preview and saida.exists():
        raise FileExistsError(f"saída já existe: {saida}")

    if not preview:
        saida.parent.mkdir(parents=True, exist_ok=True)

    linhas_lidas = 0
    linhas_escritas = 0
    palavras_escritas = 0
    inicio = time.time()

    fout = None if preview else open(saida, "w", encoding="utf-8", errors="replace", newline="\n")
    try:
        with open(entrada, "r", encoding="utf-8", errors="replace") as fin:
            for linha in fin:
                if amostra and linhas_lidas >= amostra:
                    break
                linhas_lidas += 1
                nova = limpar_linha(linha, contadores)
                if nova is None:
                    continue
                linhas_escritas += 1
                palavras_escritas += len(nova.split())
                if fout is not None:
                    fout.write(nova + "\n")
                elif preview and linhas_escritas <= 20:
                    print(f"  [{linhas_escritas:02d}] {nova[:220]}")
                if linhas_lidas % 1_000_000 == 0:
                    print(f"  ... {linhas_lidas:,} linhas lidas", file=sys.stderr, flush=True)
    finally:
        if fout is not None:
            fout.close()

    duracao = time.time() - inicio
    return {
        "entrada": str(entrada),
        "saida": None if preview else str(saida),
        "preview": preview,
        "amostra": amostra,
        "linhas_lidas": linhas_lidas,
        "linhas_escritas": linhas_escritas,
        "palavras_escritas": palavras_escritas,
        "duracao_s": round(duracao, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Limpeza de boilerplate do corpus 5B (Madras1).")
    ap.add_argument("--entrada-dir", type=Path, default=Path("dados/corpus_5b"))
    ap.add_argument("--saida-dir", type=Path, default=Path("dados/corpus_5b_limpo"))
    ap.add_argument("--padrao", default="parte_*.txt",
                    help="glob dos arquivos de entrada (default: parte_*.txt)")
    ap.add_argument("--arquivo", type=Path, action="append", default=None,
                    help="arquivo específico (pode repetir). Se omitido, usa --padrao.")
    ap.add_argument("--amostra", type=int, default=0,
                    help="processa apenas N linhas por arquivo (0 = tudo).")
    ap.add_argument("--preview", action="store_true",
                    help="não grava; mostra as primeiras linhas limpas.")
    ap.add_argument("--sobrescrever", action="store_true",
                    help="sobrescreve saídas existentes.")
    args = ap.parse_args()

    if args.arquivo:
        entradas = [p for p in args.arquivo if p.exists()]
        faltando = [str(p) for p in args.arquivo if not p.exists()]
        if faltando:
            print(f"ERRO: arquivo(s) não encontrado(s): {faltando}", file=sys.stderr)
            return 1
    else:
        entradas = sorted(args.entrada_dir.glob(args.padrao))
        entradas = [p for p in entradas if not p.name.endswith("_limpa.txt")]

    if not entradas:
        print(f"ERRO: nenhum arquivo encontrado em {args.entrada_dir} com padrão {args.padrao}",
              file=sys.stderr)
        return 1

    contadores = Counter()
    resultados: list[dict] = []

    for entrada in entradas:
        saida = args.saida_dir / f"{entrada.stem}_limpa.txt"
        if saida.exists() and not (args.sobrescrever or args.preview):
            print(f"[limpar_5b] pulando {entrada.name}: saída já existe "
                  f"({saida}). Use --sobrescrever.", file=sys.stderr)
            continue
        print(f"[limpar_5b] processando {entrada.name} -> "
              f"{'(preview)' if args.preview else saida}", flush=True)
        try:
            r = processar_arquivo(entrada, saida, contadores, args.amostra, args.preview)
        except FileExistsError as e:
            print(f"[limpar_5b] {e}", file=sys.stderr)
            continue
        resultados.append(r)
        print(f"[limpar_5b]   lidas={r['linhas_lidas']:,} "
              f"escritas={r['linhas_escritas']:,} "
              f"palavras={r['palavras_escritas']:,} "
              f"tempo={r['duracao_s']}s", flush=True)

    print("\n" + "=" * 70)
    print("RESUMO DA LIMPEZA 5B")
    print("=" * 70)
    print(f"  arquivos processados : {len(resultados)}")
    for r in resultados:
        print(f"    {Path(r['entrada']).name}: "
              f"{r['linhas_escritas']:,} linhas, {r['palavras_escritas']:,} palavras")
    print("  regras acionadas:")
    for nome, valor in contadores.most_common():
        print(f"    {nome:24s} {valor:>12,}")

    if not args.preview:
        meta = {
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "entrada_dir": str(args.entrada_dir),
            "saida_dir": str(args.saida_dir),
            "min_palavras": MIN_PALAVRAS,
            "max_fracao_simbolos": MAX_FRACAO_SIMBOLOS,
            "arquivos": resultados,
            "regras": dict(contadores),
        }
        meta_path = args.saida_dir / "limpeza_5b.meta.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)
            mf.write("\n")
        print(f"\n  meta gravado em : {meta_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
