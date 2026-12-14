#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepara o Madras1 REAL (C4 + FineWeb2) para o mix de pre-treino.

Pipeline:
  1. Fase paralela (1 processo por Parquet): amostra 1 a cada N docs por hash,
     normaliza, pre-filtra marcadores de UI e aplica o trimmer contextual
     (aparar_linha) apenas em quem tem marcador. Grava docs limpos.
  2. Fase unica: dedup exata entre arquivos, chunking (~120 palavras),
     holdout (1 a cada N chunks) e amostra de auditoria.

Nunca toca nos Parquet sinteticos: so os 14 arquivos reais em --parquet-dir.

Saida:
  <saida-dir>/madras1_treino.txt
  <saida-dir>/madras1_holdout.txt
  <saida-dir>/amostra_300_chunks.txt
  <saida-dir>/stats.json

Uso:
  python3 scripts/dados/preparar_madras1.py \
    --parquet-dir dados/corpus_real/data \
    --saida-dir dados/corpus_madras1_real/texto \
    --1-em 8 --limite-palavras 120 --holdout-1-em 2000 --workers 7
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpar_boilerplate_1b import aparar_linha  # noqa: E402

RE_FRASE = re.compile(r"(?<=[.!?…])\s+")

# Pre-filtro barato: se nao ha nenhum marcador, nao vale rodar as ~50 regexes
# do trimmer. A lista e deliberadamente ampla; falso positivo so custa tempo.
RE_MARCADOR = re.compile(
    r"(?i)\b(?:publicidade|compartilhe|compartilhar|leia mais|saiba mais|"
    r"ver mais|veja mais|continue lendo|clique aqui|assine|assinar|newsletter|"
    r"inscreva|cadastre|cadastro|login|entrar|menu|tags?|rss|cookies?|whatsapp|"
    r"facebook|instagram|twitter|youtube|linkedin|telegram|todos os direitos|"
    r"pol[ií]tica de privacidade|termos de uso|skip to|voltar ao topo|"
    r"p[aá]gina inicial|in[ií]cio|contato|quem somos|sobre n[oó]s|home|"
    r"buscar|pesquisar|download|coment[aá]rios?)\b"
)


def dividir_chunks(texto, limite, min_tail=25):
    frases = [s for s in RE_FRASE.split(texto) if s]
    chunks = []
    atual = []
    for frase in frases:
        palavras = frase.split()
        if not palavras:
            continue
        if atual and len(atual) + len(palavras) > limite:
            chunks.append(atual)
            atual = []
        if len(palavras) > limite:
            for i in range(0, len(palavras), limite):
                pedaco = palavras[i:i + limite]
                if len(pedaco) == limite:
                    chunks.append(pedaco)
                else:
                    atual = pedaco
        else:
            atual.extend(palavras)
    if atual:
        chunks.append(atual)
    if len(chunks) >= 2 and len(chunks[-1]) < min_tail:
        chunks[-2].extend(chunks.pop())
    return [" ".join(c) for c in chunks if c]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def processar_arquivo(args):
    parquet, out_path, um_em, min_palavras = args
    contadores = Counter()
    st = {
        "arquivo": str(parquet), "docs_lidos": 0, "docs_amostrados": 0,
        "docs_curtos": 0, "docs_descartados_limpeza": 0, "docs_kept": 0,
        "docs_com_marcador": 0, "palavras_lidas": 0, "palavras_kept": 0,
        "por_fonte_lida": Counter(), "por_fonte_kept": Counter(),
    }
    with open(out_path, "w", encoding="utf-8") as out:
        pf = pq.ParquetFile(parquet)
        for batch in pf.iter_batches(batch_size=20000, columns=["text", "source"]):
            textos = batch.column("text").to_pylist()
            fontes = batch.column("source").to_pylist()
            for texto, fonte in zip(textos, fontes):
                st["docs_lidos"] += 1
                if not texto:
                    continue
                normal = " ".join(texto.split())
                if not normal:
                    continue
                st["palavras_lidas"] += len(normal.split())
                st["por_fonte_lida"][fonte or "?"] += 1

                h = hashlib.blake2b(normal.encode("utf-8"), digest_size=16).digest()
                if int.from_bytes(h[:8], "little") % um_em != 0:
                    continue
                st["docs_amostrados"] += 1
                n = len(normal.split())
                if n < min_palavras:
                    st["docs_curtos"] += 1
                    continue

                if RE_MARCADOR.search(normal):
                    st["docs_com_marcador"] += 1
                    limpa, descartar = aparar_linha(normal, contadores)
                    if descartar:
                        st["docs_descartados_limpeza"] += 1
                        continue
                    limpa = " ".join(limpa.split())
                else:
                    limpa = normal
                if len(limpa.split()) < min_palavras:
                    st["docs_curtos"] += 1
                    continue

                out.write(limpa + "\n")
                st["docs_kept"] += 1
                st["por_fonte_kept"][fonte or "?"] += 1
                st["palavras_kept"] += len(limpa.split())

    st["por_fonte_lida"] = dict(st["por_fonte_lida"])
    st["por_fonte_kept"] = dict(st["por_fonte_kept"])
    st["regras_limpeza"] = dict(contadores)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", default="dados/corpus_real/data")
    ap.add_argument("--saida-dir", default="dados/corpus_madras1_real/texto")
    ap.add_argument("--1-em", dest="um_em", type=int, default=8)
    ap.add_argument("--limite-palavras", type=int, default=120)
    ap.add_argument("--holdout-1-em", type=int, default=2000)
    ap.add_argument("--min-palavras-doc", type=int, default=20)
    ap.add_argument("--auditoria", type=int, default=300)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()

    saida = Path(args.saida_dir)
    saida.mkdir(parents=True, exist_ok=True)
    treino_path = saida / "madras1_treino.txt"
    holdout_path = saida / "madras1_holdout.txt"
    amostra_path = saida / "amostra_300_chunks.txt"

    arquivos = sorted(Path(args.parquet_dir).glob("*.parquet"))
    if len(arquivos) != 14:
        print(f"AVISO: esperava 14 Parquet, achei {len(arquivos)}", file=sys.stderr)
    if not arquivos:
        raise SystemExit("nenhum Parquet encontrado")

    tmp = Path(tempfile.mkdtemp(prefix="madras1_docs_"))
    print(f"[1/2] limpeza paralela de {len(arquivos)} arquivos "
          f"({args.workers} workers) em {tmp}", flush=True)
    jobs = [(str(p), str(tmp / (p.stem + ".docs.txt")), args.um_em,
             args.min_palavras_doc) for p in arquivos]
    resultados = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(processar_arquivo, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            resultados.append(r)
            print(f"  [{i}/{len(arquivos)}] {Path(r['arquivo']).name}: "
                  f"lidos={r['docs_lidos']:,} amostrados={r['docs_amostrados']:,} "
                  f"kept={r['docs_kept']:,} palavras={r['palavras_kept']:,}",
                  flush=True)

    total = {
        "docs_lidos": sum(r["docs_lidos"] for r in resultados),
        "docs_amostrados": sum(r["docs_amostrados"] for r in resultados),
        "docs_curtos": sum(r["docs_curtos"] for r in resultados),
        "docs_com_marcador": sum(r["docs_com_marcador"] for r in resultados),
        "docs_descartados_limpeza": sum(r["docs_descartados_limpeza"] for r in resultados),
        "docs_kept": sum(r["docs_kept"] for r in resultados),
        "palavras_lidas": sum(r["palavras_lidas"] for r in resultados),
        "palavras_kept": sum(r["palavras_kept"] for r in resultados),
    }
    por_fonte_lida = Counter()
    por_fonte_kept = Counter()
    regras = Counter()
    for r in resultados:
        por_fonte_lida.update(r["por_fonte_lida"])
        por_fonte_kept.update(r["por_fonte_kept"])
        regras.update(r["regras_limpeza"])

    print(f"[2/2] dedup + chunk + holdout... "
          f"(docs limpos={total['docs_kept']:,}, palavras={total['palavras_kept']:,})",
          flush=True)
    vistos = set()
    duplicados = 0
    chunks = chunks_ho = 0
    palavras_chunks = palavras_ho = 0
    idx = 0
    with open(treino_path, "w", encoding="utf-8") as ftr, \
         open(holdout_path, "w", encoding="utf-8") as fho, \
         open(amostra_path, "w", encoding="utf-8") as fam:
        for arq in sorted(tmp.glob("*.docs.txt")):
            with open(arq, encoding="utf-8", errors="replace") as f:
                for linha in f:
                    doc = linha.rstrip("\n")
                    if not doc:
                        continue
                    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=16).digest()
                    if h in vistos:
                        duplicados += 1
                        continue
                    vistos.add(h)
                    for chunk in dividir_chunks(doc, args.limite_palavras):
                        idx += 1
                        if args.holdout_1_em > 0 and idx % args.holdout_1_em == 0:
                            fho.write(chunk + "\n")
                            chunks_ho += 1
                            palavras_ho += len(chunk.split())
                        else:
                            ftr.write(chunk + "\n")
                            chunks += 1
                            palavras_chunks += len(chunk.split())
                            if chunks <= args.auditoria:
                                fam.write(chunk + "\n")

    shutil.rmtree(tmp, ignore_errors=True)

    stats = {
        "parquet_dir": str(Path(args.parquet_dir).resolve()),
        "arquivos": [p.name for p in arquivos],
        "1_em": args.um_em,
        "limite_palavras": args.limite_palavras,
        "holdout_1_em": args.holdout_1_em,
        "min_palavras_doc": args.min_palavras_doc,
        **total,
        "docs_duplicados_entre_arquivos": duplicados,
        "chunks": chunks, "chunks_holdout": chunks_ho,
        "palavras_chunks": palavras_chunks, "palavras_holdout": palavras_ho,
        "por_fonte_lida": dict(por_fonte_lida),
        "por_fonte_kept": dict(por_fonte_kept),
        "regras_limpeza": dict(regras),
        "treino_path": str(treino_path),
        "holdout_path": str(holdout_path),
        "amostra_path": str(amostra_path),
        "treino_sha256": sha256(treino_path),
        "holdout_sha256": sha256(holdout_path),
    }
    (saida / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items()
                      if not k.startswith("por_") and k != "regras_limpeza"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
