#!/usr/bin/env python3
# scripts/dados/refinar_social_1b.py
"""Passe final sobre um corpus já limpo, removendo resíduos de redes/UI.

Existe para corrigir um arquivo gerado antes das regras de dump social sem
reprocessar 6 GB com todas as regras.  Aplica apenas:
  - descarte de linhas que são dump de widgets (muitas plataformas + CTAs);
  - remoção de runs colados de plataformas (ex.: "FacebookFacebook Twitter");
  - remoção de CTAs sociais ("Veja nosso Twitter", "Visite o canal", ...).

Uso:
  python3 scripts/dados/refinar_social_1b.py --preview --amostra 100000
  python3 scripts/dados/refinar_social_1b.py \
      --entrada dados/embeddings/limpo/gigaverbo_1b_limpo_v2.txt \
      --saida   dados/embeddings/limpo/gigaverbo_1b_limpo_v2_refinado.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import limpar_boilerplate_1b as L  # noqa: E402

VERSAO = "1.0"


def refinar_linha(linha: str, contadores: Counter) -> tuple[str, bool]:
    """Retorna (nova_linha_sem_\\n, descartar)."""
    t = linha.strip()
    if not t:
        return "", False
    if len(t.split()) <= L.LIMITE_CURTA:
        return linha.rstrip("\n"), False

    plataformas = len({m.group(0).lower() for m in L.RE_PLATAFORMA.finditer(t)})
    ui_ctas = len(L.RE_UI_CTA.findall(t))

    if plataformas >= 4 and ui_ctas >= 3:
        contadores["ui_dump"] += 1
        return "", True

    removeu = False
    if plataformas >= 3:
        t, n = L.RE_PLATAFORMA_RUN.subn(" ", t)
        if n:
            contadores["plataforma_run"] += n
            removeu = True

    t, n = L.RE_SOCIAL_CTA.subn(" ", t)
    if n:
        contadores["social_cta"] += n
        removeu = True

    if not removeu:
        return linha.rstrip("\n"), False

    t = L._limpar_sobras(t)
    if len(t.split()) < L.MIN_PALAVRAS_RESTANTES:
        contadores["linha_lixo"] += 1
        return "", True

    contadores["aparada"] += 1
    return t, False


def main() -> int:
    ap = argparse.ArgumentParser(description="Passe final de resíduos sociais/UI.")
    ap.add_argument("--entrada", type=Path,
                    default=Path("dados/embeddings/limpo/gigaverbo_1b_limpo_v2.txt"))
    ap.add_argument("--saida", type=Path,
                    default=Path("dados/embeddings/limpo/gigaverbo_1b_limpo_v2_refinado.txt"))
    ap.add_argument("--amostra", type=int, default=0, help="Processa só N linhas (0 = tudo).")
    ap.add_argument("--preview", action="store_true", help="Não grava; só mostra exemplos.")
    ap.add_argument("--exemplos", type=int, default=8)
    args = ap.parse_args()

    if not args.entrada.exists():
        print(f"ERRO: entrada não encontrada: {args.entrada}", file=sys.stderr)
        return 1
    if not args.preview and args.saida.resolve() == args.entrada.resolve():
        print("ERRO: --saida não pode ser igual a --entrada", file=sys.stderr)
        return 1
    if not args.preview and args.saida.exists():
        print(f"ERRO: saída já existe, não sobrescrevo: {args.saida}", file=sys.stderr)
        return 1

    contadores = Counter()
    linhas = 0
    descartadas = 0
    exemplos_drop = []
    exemplos_apar = []
    inicio = time.time()
    saida = None
    if not args.preview:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        saida = open(args.saida, "w", encoding="utf-8", errors="replace", newline="\n")

    try:
        with open(args.entrada, "rb") as f:
            for linha_bytes in f:
                if args.amostra and linhas >= args.amostra:
                    break
                linhas += 1
                linha = linha_bytes.decode("utf-8", errors="replace")
                nova, descartar = refinar_linha(linha, contadores)
                if descartar:
                    descartadas += 1
                    if len(exemplos_drop) < args.exemplos and linha.strip():
                        exemplos_drop.append(linha.strip())
                    if saida:
                        saida.write("\n")
                    continue
                if nova != linha.rstrip("\n") and len(exemplos_apar) < args.exemplos:
                    exemplos_apar.append((linha.strip(), nova))
                if saida:
                    saida.write(nova + "\n")
    finally:
        if saida:
            saida.close()

    print("=" * 78)
    print("REFINO SOCIAL/UI")
    print("=" * 78)
    print(f"  entrada          : {args.entrada}")
    if not args.preview:
        print(f"  saída            : {args.saida}")
    print(f"  linhas lidas     : {linhas:,}")
    print(f"  linhas descartadas: {descartadas:,}")
    print(f"  tempo            : {time.time() - inicio:.1f} s")
    for nome, valor in contadores.most_common():
        print(f"    {nome:16s} {valor:>10,}")

    if args.preview:
        print("\n" + "=" * 78)
        print("DESCARTADAS")
        for e in exemplos_drop:
            print(f"  {L._resumo(e, 300)}")
        print("\n" + "=" * 78)
        print("APARADAS")
        for antes, depois in exemplos_apar:
            print(f"  ANTES : {L._resumo(antes, 220)}")
            print(f"  DEPOIS: {L._resumo(depois, 220)}\n")
    else:
        meta = {
            "entrada": str(args.entrada),
            "saida": str(args.saida),
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "linhas_lidas": linhas,
            "linhas_descartadas": descartadas,
            "regras": dict(contadores),
            "duracao_s": round(time.time() - inicio, 1),
        }
        meta_path = args.saida.with_suffix(".meta.json")
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)
            mf.write("\n")
        print(f"  meta             : {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
