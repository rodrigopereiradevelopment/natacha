#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Monta a amostra equilibrada para treinar o BPE 16k.

Mistura Carolina (55% dos bytes) + Madras1 real filtrado (45%), usando os
chunks de treino ja limpos. Dentro da Carolina, o legislativo fica limitado a
--leg-cap-frac do orcamento Carolina (mesma politica do mix final) para o
tokenizer nao ficar juridico demais.

As linhas sao intercaladas em blocos para o arquivo ja sair misturado (nao
depende do shuffle do sentencepiece).

Saida:
  <saida-dir>/amostra_tokenizer_16k.txt
  <saida-dir>/amostra_tokenizer_16k.stats.json  (bytes/linhas por fonte + sha256)

Uso:
  python3 scripts/dados/amostra_tokenizer.py \
    --saida-dir dados/embeddings/bpe_16k --mb 400
"""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path("dados/corpus_carolina/texto")
MADRAS = Path("dados/corpus_madras1_real/texto")

FONTES_CAROLINA = ["wik", "leg", "jud", "uni", "soc", "pub"]
FONTE_MADRAS = "madras1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def formato_bytes(n):
    for unidade in ("B", "KB", "MB", "GB"):
        if n < 1024 or unidade == "GB":
            return f"{n:.1f} {unidade}"
        n /= 1024


def caminho_fonte(nome):
    if nome == FONTE_MADRAS:
        return MADRAS / "madras1_treino.txt"
    return BASE / f"{nome}_treino.txt"


def contar_linhas(path):
    total = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for linha in f:
            if linha.strip():
                total += 1
    return total


def amostrar(path, alvo_bytes, seed):
    """Amostra ~alvo_bytes com passo uniforme em linhas (deterministico).

    O passo e calculado em bytes e convertido para indice de linha: amostrar
    por acumulador de bytes erra feio quando o passo fica menor que uma linha
    (yield em toda linha e o arquivo sai inteiro).
    """
    total = path.stat().st_size
    n_linhas = contar_linhas(path)
    if alvo_bytes >= total or n_linhas == 0:
        with open(path, encoding="utf-8", errors="replace") as f:
            for linha in f:
                if linha.strip():
                    yield linha.rstrip("\n")
        return
    alvo_linhas = max(1, int(round(n_linhas * alvo_bytes / total)))
    stride = n_linhas / alvo_linhas
    # deslocamento inicial deterministico em [0, stride)
    semente = int(hashlib.sha256(f"{path}|{seed}".encode()).hexdigest()[:8], 16)
    prox = (semente % 1000) / 1000.0 * stride
    i = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for linha in f:
            if not linha.strip():
                continue
            if i >= prox:
                yield linha.rstrip("\n")
                prox += stride
            i += 1


def intercalar(fontes, saida, bloco=500):
    """Escreve as fontes intercaladas em blocos proporcionais ao orcamento."""
    ativos = [True] * len(fontes)
    pesos = [f["alvo_bytes"] for f in fontes]
    total_peso = sum(pesos)
    cotas = [max(1, int(round(bloco * p / total_peso))) for p in pesos]
    escritos = [0] * len(fontes)
    linhas = [0] * len(fontes)
    while any(ativos):
        for i, fonte in enumerate(fontes):
            if not ativos[i]:
                continue
            emitidos = 0
            while emitidos < cotas[i]:
                try:
                    linha = next(fonte["gerador"])
                except StopIteration:
                    ativos[i] = False
                    break
                saida.write(linha + "\n")
                escritos[i] += len(linha.encode("utf-8")) + 1
                linhas[i] += 1
                emitidos += 1
    return escritos, linhas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida-dir", default="dados/embeddings/bpe_16k")
    ap.add_argument("--mb", type=float, default=400.0,
                    help="tamanho alvo da amostra em MB")
    ap.add_argument("--carolina-frac", type=float, default=0.55)
    ap.add_argument("--leg-cap-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    saida = Path(args.saida_dir)
    saida.mkdir(parents=True, exist_ok=True)
    amostra_path = saida / "amostra_tokenizer_16k.txt"
    stats_path = saida / "amostra_tokenizer_16k.stats.json"

    alvo_total = int(args.mb * 1024 * 1024)
    alvo_carolina = int(alvo_total * args.carolina_frac)
    alvo_madras = alvo_total - alvo_carolina

    disponivel = {}
    for nome in FONTES_CAROLINA:
        p = caminho_fonte(nome)
        if not p.exists():
            raise SystemExit(f"fonte ausente (Carolina ainda rodando?): {p}")
        disponivel[nome] = p.stat().st_size
    p_madras = caminho_fonte(FONTE_MADRAS)
    if not p_madras.exists():
        raise SystemExit(f"fonte ausente (Madras ainda rodando?): {p_madras}")
    disponivel[FONTE_MADRAS] = p_madras.stat().st_size

    # distribuicao proporcional dentro da Carolina, com cap do legislativo
    total_car = sum(disponivel[n] for n in FONTES_CAROLINA)
    orc_car = {n: alvo_carolina * disponivel[n] / total_car
               for n in FONTES_CAROLINA}
    cap_leg = alvo_carolina * args.leg_cap_frac
    if orc_car["leg"] > cap_leg:
        excedente = orc_car["leg"] - cap_leg
        orc_car["leg"] = cap_leg
        outros = [n for n in FONTES_CAROLINA if n != "leg"]
        total_outros = sum(disponivel[n] for n in outros)
        for n in outros:
            orc_car[n] += excedente * disponivel[n] / total_outros

    fontes = []
    for nome in FONTES_CAROLINA:
        p = caminho_fonte(nome)
        orcamento = int(min(orc_car[nome], disponivel[nome]))
        fonte = {
            "nome": nome, "grupo": "carolina", "path": str(p),
            "bytes_disponiveis": disponivel[nome],
            "alvo_bytes": orcamento,
            "gerador": amostrar(p, orcamento, args.seed),
        }
        fontes.append(fonte)
        print(f"{nome:8s} disp={formato_bytes(disponivel[nome]):>10s} "
              f"alvo={formato_bytes(orcamento):>10s}")

    orcamento_madras = int(min(alvo_madras, disponivel[FONTE_MADRAS]))
    fontes.append({
        "nome": FONTE_MADRAS, "grupo": "madras1", "path": str(p_madras),
        "bytes_disponiveis": disponivel[FONTE_MADRAS],
        "alvo_bytes": orcamento_madras,
        "gerador": amostrar(p_madras, orcamento_madras, args.seed),
    })
    print(f"{FONTE_MADRAS:8s} disp={formato_bytes(disponivel[FONTE_MADRAS]):>10s} "
          f"alvo={formato_bytes(orcamento_madras):>10s}")

    print(f"\nescrevendo {amostra_path} ...", flush=True)
    with open(amostra_path, "w", encoding="utf-8") as out:
        escritos, linhas = intercalar(fontes, out)

    total_bytes = sum(escritos)
    total_linhas = sum(linhas)
    stats = {
        "amostra_path": str(amostra_path),
        "alvo_bytes": alvo_total,
        "bytes_escritos": total_bytes,
        "linhas": total_linhas,
        "carolina_frac": args.carolina_frac,
        "leg_cap_frac": args.leg_cap_frac,
        "seed": args.seed,
        "por_fonte": {
            f["nome"]: {
                "grupo": f["grupo"],
                "path": f["path"],
                "bytes_disponiveis": f["bytes_disponiveis"],
                "alvo_bytes": f["alvo_bytes"],
                "bytes_escritos": escritos[i],
                "linhas": linhas[i],
            }
            for i, f in enumerate(fontes)
        },
        "sha256": sha256(amostra_path),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"\ntotal: {formato_bytes(total_bytes)} em {total_linhas:,} linhas")
    print(f"sha256: {stats['sha256']}")
    print(f"stats: {stats_path}")


if __name__ == "__main__":
    main()
