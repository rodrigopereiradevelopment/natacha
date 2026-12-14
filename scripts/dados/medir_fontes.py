#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mede tokens BPE (16k) por fonte do mix e gera o tpp.json usado pelo mix.

Roda o medir_corpus em paralelo (um processo por fonte) e calcula:
  tokens/palavra (tpp) e taxa de <unk>.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

VOCAB_PADRAO = "dados/embeddings/holdout/fase6/bpe_v2/vocab.json"
BIN_PADRAO = "/tmp/opencode/medir_corpus"

FONTES = {
    "wik": "dados/corpus_carolina/texto/wik_treino.txt",
    "leg": "dados/corpus_carolina/texto/leg_treino.txt",
    "jud": "dados/corpus_carolina/texto/jud_treino.txt",
    "uni": "dados/corpus_carolina/texto/uni_treino.txt",
    "soc": "dados/corpus_carolina/texto/soc_treino.txt",
    "pub": "dados/corpus_carolina/texto/pub_treino.txt",
    "madras1": "dados/corpus_madras1_real/texto/madras1_treino.txt",
}


def rodar(item, vocab, binario):
    nome, caminho, outdir = item
    saida = Path(outdir) / f"{nome}.json"
    proc = subprocess.run([binario, caminho, vocab, str(saida)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return nome, {"erro": proc.stderr[-2000:]}
    return nome, json.loads(Path(saida).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida-dir", default="dados/corpus_mix/medicoes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fontes", default=",".join(FONTES))
    ap.add_argument("--vocab", default=VOCAB_PADRAO,
                    help="vocab.json do tokenizer usado na medicao")
    ap.add_argument("--bin", default=BIN_PADRAO,
                    help="binario medir_corpus compilado")
    args = ap.parse_args()

    outdir = Path(args.saida_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    itens = [(n, FONTES[n], str(outdir)) for n in args.fontes.split(",")
             if n in FONTES and Path(FONTES[n]).exists()]

    res = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(rodar, it, args.vocab, args.bin): it[0] for it in itens}
        for i, fut in enumerate(as_completed(futs), 1):
            nome, r = fut.result()
            res[nome] = r
            if "erro" in r:
                print(f"[{i}/{len(itens)}] {nome}: ERRO {r['erro']}", flush=True)
            else:
                pal = r["palavras"] or 1
                tpp = r["tokens_bpe_v2"] / pal
                unk = r["tokens_unk"] / max(1, r["tokens_bpe_v2"])
                print(f"[{i}/{len(itens)}] {nome:8s} linhas={r['linhas_nao_vazias']:,} "
                      f"palavras={r['palavras']:,} tokens={r['tokens_bpe_v2']:,} "
                      f"tpp={tpp:.4f} unk={unk*100:.3f}%", flush=True)

    tpp = {}
    for nome, r in res.items():
        if r.get("palavras"):
            tpp[nome] = r["tokens_bpe_v2"] / r["palavras"]
    (outdir / "tpp.json").write_text(json.dumps(tpp, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    (outdir / "vocab.usado.json").write_text(
        json.dumps({"vocab": str(Path(args.vocab).resolve())},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "fontes.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"tpp: {outdir / 'tpp.json'}")


if __name__ == "__main__":
    main()
