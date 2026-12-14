#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Monta o mix final Carolina + Madras1 real com orcamento em tokens.

Politica (padrao):
  - alvo total: 1,5B tokens
  - Carolina: 55% do total; Madras1 real filtrado: 45%
  - legislativo (leg) limitado a 20% do orcamento Carolina
  - cada fonte e amostrada uniformemente (stride) para caber no orcamento
  - treino e holdout sao intercalados nas mesmas proporcoes

As estimativas de tokens usam tokens/palavra medidos por fonte com o BPE
definitivo (16k) num arquivo de amostra; o total final e medido depois com
medir_corpus.

Uso:
  python3 scripts/dados/montar_mix.py \
    --tpp-json dados/corpus_mix/medicoes/tpp.json \
    --saida-dir dados/corpus_mix --alvo-tokens 1500000000
"""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path("dados/corpus_carolina/texto")
MADRAS = Path("dados/corpus_madras1_real/texto")

FONTES_CAROLINA = [
    ("wik", BASE / "wik_treino.txt", BASE / "wik_holdout.txt"),
    ("leg", BASE / "leg_treino.txt", BASE / "leg_holdout.txt"),
    ("jud", BASE / "jud_treino.txt", BASE / "jud_holdout.txt"),
    ("uni", BASE / "uni_treino.txt", BASE / "uni_holdout.txt"),
    ("soc", BASE / "soc_treino.txt", BASE / "soc_holdout.txt"),
    ("pub", BASE / "pub_treino.txt", BASE / "pub_holdout.txt"),
]
FONTE_MADRAS = ("madras1", MADRAS / "madras1_treino.txt",
               MADRAS / "madras1_holdout.txt")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def contar_arquivo(path):
    """(linhas nao vazias, palavras) — uma passada."""
    linhas = palavras = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for linha in f:
            if linha.strip():
                linhas += 1
                palavras += len(linha.split())
    return linhas, palavras


def selecionar(path, fracao, n_linhas):
    """Gera linhas amostradas uniformemente (~fracao do arquivo).

    O passo e em indice de linha, nao em bytes/palavras: acumulador por peso
    estoura o orcamento quando o passo fica menor que uma linha.
    """
    if fracao >= 1.0:
        with open(path, encoding="utf-8", errors="replace") as f:
            for linha in f:
                if linha.strip():
                    yield linha.rstrip("\n")
        return
    alvo_linhas = max(1, int(round(n_linhas * fracao)))
    stride = n_linhas / alvo_linhas
    prox = 0.0
    i = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for linha in f:
            linha = linha.rstrip("\n")
            if not linha.strip():
                continue
            if i >= prox:
                yield linha
                prox += stride
            i += 1


def intercalar(geradores, pesos, lote=4000):
    """Intercala streams por peso, emitindo lotes proporcionais."""
    total_peso = sum(pesos)
    cotas = [max(1, int(round(p / total_peso * lote))) for p in pesos]
    ativos = [True] * len(geradores)
    while any(ativos):
        for i, g in enumerate(geradores):
            if not ativos[i]:
                continue
            emitidos = 0
            while emitidos < cotas[i]:
                try:
                    yield next(g)
                    emitidos += 1
                except StopIteration:
                    ativos[i] = False
                    break


def empacotar(gerador, tpp, alvo_tokens):
    """Agrupa linhas consecutivas da mesma fonte ate ~alvo_tokens por linha.

    Esta versao nunca deixa a linha passar do alvo: o flush acontece ANTES de
    adicionar a proxima linha, entao nada e truncado pelo max_seq (512) no
    carregamento. Os chunks tem ~120 palavras (~170 tokens), entao a linha
    tipica fica com 2 chunks.
    """
    if alvo_tokens <= 0:
        yield from gerador
        return
    buf = []
    palavras = 0
    for linha in gerador:
        w = len(linha.split())
        if buf and (palavras + w) * tpp > alvo_tokens:
            yield " ".join(buf)
            buf = []
            palavras = 0
        buf.append(linha)
        palavras += w
    if buf:
        yield " ".join(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpp-json", required=True,
                    help='{"wik":1.5,...,"madras1":1.81}')
    ap.add_argument("--saida-dir", default="dados/corpus_mix")
    ap.add_argument("--alvo-tokens", type=int, default=1_500_000_000)
    ap.add_argument("--carolina-frac", type=float, default=0.55)
    ap.add_argument("--leg-cap-frac", type=float, default=0.20,
                    help="fracao maxima do orcamento Carolina para o legislativo")
    ap.add_argument("--holdout-tokens", type=int, default=500_000)
    ap.add_argument("--pack-tokens", type=int, default=448,
                    help="agrupa linhas consecutivas ate ~N tokens (0 desliga)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tpp = json.loads(Path(args.tpp_json).read_text(encoding="utf-8"))
    saida = Path(args.saida_dir)
    saida.mkdir(parents=True, exist_ok=True)
    treino_path = saida / "mix_treino.txt"
    holdout_path = saida / "mix_holdout.txt"

    fontes = [(n, t, h, "carolina") for n, t, h in FONTES_CAROLINA]
    fontes.append((FONTE_MADRAS[0], FONTE_MADRAS[1], FONTE_MADRAS[2], "madras1"))

    info = {}
    for nome, tr, ho, grupo in fontes:
        if not tr.exists():
            raise SystemExit(f"fonte ausente: {tr}")
        linhas, palavras = contar_arquivo(tr)
        taxa = float(tpp[nome])
        info[nome] = {
            "grupo": grupo, "treino": str(tr), "holdout": str(ho),
            "linhas": linhas, "palavras": palavras, "tpp": taxa,
            "tokens_estimados": int(palavras * taxa),
        }
        print(f"{nome:10s} linhas={linhas:>10,} palavras={palavras:>12,} "
              f"tpp={taxa:.4f} tokens~{info[nome]['tokens_estimados']:>13,}")

    alvo_carolina = int(args.alvo_tokens * args.carolina_frac)

    # capacidade da Carolina, com cap do legislativo
    cap_leg = int(alvo_carolina * args.leg_cap_frac)
    disp = {}
    for nome, _, _, grupo in fontes:
        if grupo != "carolina":
            continue
        est = info[nome]["tokens_estimados"]
        disp[nome] = min(est, cap_leg) if nome == "leg" else est
    cap_carolina = sum(disp.values())
    usar_carolina = min(alvo_carolina, cap_carolina)

    # distribuicao proporcional dentro da Carolina
    orcamento = {}
    for nome in disp:
        if cap_carolina > 0:
            orcamento[nome] = usar_carolina * disp[nome] / cap_carolina
        else:
            orcamento[nome] = 0.0

    # Madras1 recebe o resto
    resto = args.alvo_tokens - usar_carolina
    est_madras = info["madras1"]["tokens_estimados"]
    orcamento["madras1"] = min(resto, est_madras)

    print("\n--- orcamento ---")
    for nome, _, _, grupo in fontes:
        o = orcamento.get(nome, 0)
        w = info[nome]["palavras"]
        frac = o / info[nome]["tokens_estimados"] if info[nome]["tokens_estimados"] else 0
        info[nome]["orcamento_tokens"] = int(o)
        info[nome]["fracao_usada"] = frac
        info[nome]["palavras_orcadas"] = int(round(o / info[nome]["tpp"]))
        print(f"{nome:10s} tokens={o:>13,.0f} ({frac*100:5.1f}% da fonte) "
              f"palavras~{info[nome]['palavras_orcadas']:>12,}")
    total_orcado = sum(orcamento.values())
    print(f"{'TOTAL':10s} tokens={total_orcado:>13,.0f}")

    # streams de treino
    gens_tr = []
    pesos_tr = []
    for nome, tr, ho, grupo in fontes:
        frac = info[nome]["fracao_usada"]
        if frac <= 0:
            continue
        gens_tr.append(empacotar(selecionar(tr, frac, info[nome]["linhas"]),
                                 info[nome]["tpp"], args.pack_tokens))
        pesos_tr.append(orcamento[nome])

    linhas = 0
    palavras = 0
    with open(treino_path, "w", encoding="utf-8") as out:
        for linha in intercalar(gens_tr, pesos_tr):
            out.write(linha + "\n")
            linhas += 1
            palavras += len(linha.split())
    print(f"\ntreino: {linhas:,} linhas, {palavras:,} palavras")

    # holdout intercalado nas mesmas proporcoes, com limite de tokens
    gens_ho = []
    pesos_ho = []
    for nome, tr, ho, grupo in fontes:
        if not ho.exists():
            continue
        linhas_ho_fonte, palavras_ho_fonte = contar_arquivo(ho)
        tokens_ho_fonte = max(1, int(palavras_ho_fonte * info[nome]["tpp"]))
        frac_ho = min(1.0, args.holdout_tokens / tokens_ho_fonte)
        info[nome]["holdout_linhas"] = linhas_ho_fonte
        info[nome]["holdout_palavras"] = palavras_ho_fonte
        info[nome]["holdout_tokens_estimados"] = tokens_ho_fonte
        info[nome]["holdout_fracao_usada"] = frac_ho
        gens_ho.append(empacotar(
            selecionar(ho, frac_ho, linhas_ho_fonte), info[nome]["tpp"],
            args.pack_tokens))
        pesos_ho.append(orcamento[nome])
    linhas_ho = 0
    palavras_ho = 0
    tpp_medio = (sum(orcamento.values()) /
                 max(1e-9, sum(o / info[n]["tpp"] for n, o in orcamento.items())))
    alvo_palavras_ho = args.holdout_tokens / max(tpp_medio, 1e-6)
    with open(holdout_path, "w", encoding="utf-8") as out:
        for linha in intercalar(gens_ho, pesos_ho):
            if palavras_ho >= alvo_palavras_ho:
                break
            out.write(linha + "\n")
            linhas_ho += 1
            palavras_ho += len(linha.split())
    print(f"holdout: {linhas_ho:,} linhas, {palavras_ho:,} palavras")

    meta = {
        "alvo_tokens": args.alvo_tokens,
        "pack_tokens": args.pack_tokens,
        "carolina_frac": args.carolina_frac,
        "leg_cap_frac": args.leg_cap_frac,
        "tpp_json": str(Path(args.tpp_json).resolve()),
        "fontes": info,
        "total_orcado_tokens": int(total_orcado),
        "treino": {
            "path": str(treino_path), "linhas": linhas, "palavras": palavras,
            "tokens_estimados": int(sum(
                info[n]["palavras_orcadas"] * info[n]["tpp"] for n in info
                if info[n]["fracao_usada"] > 0)),
            "sha256": sha256(treino_path),
        },
        "holdout": {
            "path": str(holdout_path), "linhas": linhas_ho, "palavras": palavras_ho,
            "sha256": sha256(holdout_path),
        },
    }
    (saida / "mix_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    # Hashes explicitos: o holdout e congelado antes de qualquer treino.
    (saida / "mix_treino.sha256").write_text(
        f"{meta['treino']['sha256']}  {treino_path}\n", encoding="utf-8")
    (saida / "holdout_mix.sha256").write_text(
        f"{meta['holdout']['sha256']}  {holdout_path}\n", encoding="utf-8")
    print(f"meta: {saida / 'mix_meta.json'}")
    print(f"holdout congelado: {saida / 'holdout_mix.sha256'}")


if __name__ == "__main__":
    main()
