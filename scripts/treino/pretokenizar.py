#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Converte um corpus de texto em shards binarios uint16 para pre-treino.

Motivacao: tokenizar 5 GB a cada execucao custa ~30 min e carregar tudo como
vector<vector<int>> custa ~7 GB de RAM. Os shards guardam os ids ja
tokenizados (uint16), com indice de offsets por linha, permitindo leitura
por shard, shuffle e retomada.

Layout dos arquivos (little-endian):

  shard_00000.tok
    magic   "NTSH"       4 bytes
    versao  uint32       1
    n_tok   uint64
    vocab   uint8[32]    sha256 do vocab.json usado
    tokens  uint16[n_tok]

  shard_00000.idx
    magic   "NTSI"       4 bytes
    versao  uint32       1
    n_lin   uint64
    offs    uint32[n_lin + 1]   inicio de cada linha (+ sentinela)

  shards_manifest.json
    fonte, fonte_sha256, vocab, vocab_sha256, bos, eos, max_seq,
    total_tokens, total_linhas, tokens_por_shard e a lista de shards
    (arquivo, indice, tokens, linhas, bytes, sha256).

Cada linha do texto vira [bos] + ids + [eos]. Linhas maiores que max_seq sao
fatiadas em janelas de (max_seq - 2) ids, cada uma com bos/eos proprios, para
nao perder texto (o load_data antigo truncava ~5,4% das linhas).

Uso:
  python3 scripts/treino/pretokenizar.py \
      --entrada dados/corpus_mix/mix_treino.txt \
      --saida-dir dados/pretok_16k \
      --vocab dados/embeddings/bpe_16k/vocab_16k.json \
      --model dados/embeddings/bpe_16k/bpe_16k.model \
      --max-seq 512 --tokens-por-shard 67108864
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from array import array
from pathlib import Path

BOS, EOS = 1, 2
MAGIC_TOK = b"NTSH"
MAGIC_IDX = b"NTSI"
VERSAO = 1


def sha256_arquivo(path: Path, bloco: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bloco)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class ShardWriter:
    def __init__(self, saida_dir: Path, indice: int, vocab_sha: bytes,
                 tokens_por_shard: int):
        self.dir = saida_dir
        self.indice = indice
        self.vocab_sha = vocab_sha
        self.limite = tokens_por_shard
        self.nome_tok = f"shard_{indice:05d}.tok"
        self.nome_idx = f"shard_{indice:05d}.idx"
        self.tokens = array("H")
        self.offsets = array("I")
        self.offsets.append(0)
        self.fechado = False

    def adicionar(self, ids: list[int]) -> None:
        self.tokens.extend(ids)
        self.offsets.append(len(self.tokens))

    def cheio(self) -> bool:
        return len(self.tokens) >= self.limite

    def fechar(self) -> dict:
        p_tok = self.dir / self.nome_tok
        p_idx = self.dir / self.nome_idx
        with open(p_tok, "wb") as f:
            f.write(MAGIC_TOK)
            f.write(struct.pack("<I", VERSAO))
            f.write(struct.pack("<Q", len(self.tokens)))
            f.write(self.vocab_sha)
            self.tokens.tofile(f)
        with open(p_idx, "wb") as f:
            f.write(MAGIC_IDX)
            f.write(struct.pack("<I", VERSAO))
            f.write(struct.pack("<Q", len(self.offsets) - 1))
            self.offsets.tofile(f)
        self.fechado = True
        return {
            "arquivo": self.nome_tok,
            "indice": self.nome_idx,
            "tokens": len(self.tokens),
            "linhas": len(self.offsets) - 1,
            "bytes": p_tok.stat().st_size,
            "sha256": sha256_arquivo(p_tok),
            "indice_sha256": sha256_arquivo(p_idx),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", type=Path, required=True)
    ap.add_argument("--saida-dir", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True,
                    help="modelo .model do sentencepiece")
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--tokens-por-shard", type=int, default=64 << 20)
    ap.add_argument("--lote", type=int, default=20000,
                    help="linhas por lote de tokenizacao")
    ap.add_argument("--limite-linhas", type=int, default=0,
                    help="0 = arquivo inteiro (para testes)")
    ap.add_argument("--min-tokens", type=int, default=3)
    args = ap.parse_args()

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(args.model))
    vocab_sha_hex = sha256_arquivo(args.vocab)
    vocab_sha = bytes.fromhex(vocab_sha_hex)
    print(f"vocab {args.vocab}: sha256 {vocab_sha_hex}", flush=True)

    args.saida_dir.mkdir(parents=True, exist_ok=True)
    janela = args.max_seq - 2  # espaco para bos/eos
    if janela < 8:
        print("max_seq pequeno demais", file=sys.stderr)
        return 2

    t0 = time.time()
    print("calculando sha256 da fonte...", flush=True)
    fonte_sha = sha256_arquivo(args.entrada)
    print(f"fonte sha256 {fonte_sha} ({time.time()-t0:.1f}s)", flush=True)

    total_tokens = 0
    total_linhas = 0
    fatiadas = 0
    descartadas = 0
    shards: list[dict] = []
    writer = ShardWriter(args.saida_dir, len(shards), vocab_sha,
                         args.tokens_por_shard)
    max_id = 0

    def publicar() -> dict:
        nonlocal writer
        info = writer.fechar()
        shards.append(info)
        print(f"  {info['arquivo']}: {info['tokens']:,} tokens, "
              f"{info['linhas']:,} linhas, {info['bytes']/1e6:.0f} MB", flush=True)
        writer = ShardWriter(args.saida_dir, len(shards), vocab_sha,
                             args.tokens_por_shard)
        return info

    lote: list[str] = []

    def processar(lote: list[str]) -> None:
        nonlocal total_tokens, total_linhas, fatiadas, descartadas, max_id
        for ids in sp.encode(lote, out_type=int):
            if ids:
                max_id = max(max_id, max(ids))
            if len(ids) + 2 <= args.max_seq:
                if len(ids) + 2 < args.min_tokens:
                    descartadas += 1
                    continue
                seq = [BOS] + ids + [EOS]
                writer.adicionar(seq)
                total_tokens += len(seq)
                total_linhas += 1
            else:
                fatiadas += 1
                for i in range(0, len(ids), janela):
                    pedaco = ids[i:i + janela]
                    if len(pedaco) + 2 < args.min_tokens:
                        descartadas += 1
                        continue
                    seq = [BOS] + pedaco + [EOS]
                    writer.adicionar(seq)
                    total_tokens += len(seq)
                    total_linhas += 1
            if writer.cheio():
                publicar()

    with open(args.entrada, encoding="utf-8", errors="replace") as f:
        for i, linha in enumerate(f, 1):
            if args.limite_linhas and i > args.limite_linhas:
                break
            linha = linha.rstrip("\n")
            if not linha.strip():
                continue
            lote.append(linha)
            if len(lote) >= args.lote:
                processar(lote)
                lote = []
                if i % 200000 == 0:
                    print(f"[{i:,} linhas] {total_tokens/1e6:.1f}M tokens "
                          f"({time.time()-t0:.0f}s)", flush=True)
    if lote:
        processar(lote)
    if len(writer.tokens):
        publicar()

    manifest = {
        "versao": VERSAO,
        "dtype": "uint16",
        "fonte": str(args.entrada),
        "fonte_sha256": fonte_sha,
        "vocab": str(args.vocab),
        "vocab_sha256": vocab_sha_hex,
        "model": str(args.model),
        "bos": BOS,
        "eos": EOS,
        "max_seq": args.max_seq,
        "janela_sem_especiais": janela,
        "min_tokens": args.min_tokens,
        "politica": "linha= [bos]+ids+[eos]; linhas longas fatiadas em janelas",
        "total_tokens": total_tokens,
        "total_linhas": total_linhas,
        "linhas_fatiadas": fatiadas,
        "linhas_descartadas": descartadas,
        "max_id": max_id,
        "tokens_por_shard": args.tokens_por_shard,
        "shards": shards,
    }
    p = args.saida_dir / "shards_manifest.json"
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    print(f"\nmanifest: {p}")
    print(f"total: {total_tokens:,} tokens em {total_linhas:,} linhas "
          f"({len(shards)} shards), {time.time()-t0:.0f}s")
    print(f"sliced: {fatiadas:,} linhas | descartadas: {descartadas:,} | "
          f"max_id: {max_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
