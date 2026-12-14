#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extrai o texto do corpus Carolina (XML/TEI) e prepara chunks de treino.

Cada documento TEI vira uma linha (paragrafos separados por \\x1f). Depois os
documentos sao deduplicados (hash exato), fatiados em chunks de ate N palavras
(respeitando fim de frase quando possivel) e separados em treino/holdout.

Saida por taxonomia:
  <saida>/<tax>_treino.txt    um chunk por linha
  <saida>/<tax>_holdout.txt   1 a cada --holdout-1-em chunks
  <saida>/amostra_<tax>.txt   100 chunks para auditoria
  <saida>/stats.json          contagens e hashes

Uso:
  python3 scripts/dados/preparar_carolina.py \
    --carolina-dir dados/corpus_carolina --saida-dir dados/corpus_carolina/texto \
    --workers 4 --limite-palavras-chunk 120
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

TEI = "{http://www.tei-c.org/ns/1.0}"
SEP_PARA = "\x1f"


# ---------------------------------------------------------------- extracao
def extrair_arquivo(args):
    """Extrai um .xml.gz em um .docs.txt (um documento por linha)."""
    xml_path, out_path, min_palavras = args
    docs = 0
    curtos = 0
    palavras = 0
    try:
        from lxml import etree
    except Exception as exc:  # pragma: no cover
        return {"arquivo": str(xml_path), "erro": f"lxml: {exc}"}

    with gzip.open(xml_path, "rb") as gz, open(out_path, "w", encoding="utf-8") as out:
        context = etree.iterparse(
            gz, events=("end",), tag=f"{TEI}TEI",
            huge_tree=True, recover=True, encoding="utf-8",
        )
        for _, tei in context:
            body = tei.find(f"{TEI}text/{TEI}body")
            if body is None:
                body = tei.find(f".//{TEI}body")
            if body is None:
                tei.clear()
                continue
            paras = []
            for p in body.iter(f"{TEI}p"):
                txt = " ".join("".join(p.itertext()).split())
                if txt:
                    paras.append(txt)
            texto = f" {SEP_PARA} ".join(paras)
            n = len(texto.replace(SEP_PARA, " ").split())
            if n < min_palavras:
                curtos += 1
            else:
                out.write(texto.replace("\n", " ").replace("\r", " ") + "\n")
                docs += 1
                palavras += n
            # libera memoria do documento processado
            tei.clear()
            while tei.getprevious() is not None:
                del tei.getparent()[0]
    return {
        "arquivo": str(xml_path), "docs_ok": docs, "docs_curtos": curtos,
        "palavras_ok": palavras,
    }


# ---------------------------------------------------------------- chunking
RE_FRASE = re.compile(r"(?<=[.!?…])\s+")


def dividir_chunks(texto, limite, min_tail=25):
    """Packing guloso de frases em chunks de ate `limite` palavras."""
    frases = []
    for para in texto.split(SEP_PARA):
        para = " ".join(para.split())
        if not para:
            continue
        frases.extend(s for s in RE_FRASE.split(para) if s)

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
    # Chunk inicial curto (documento comecando com frase curta): funde no
    # seguinte.  O pop() precisa vir antes do indice, senao chunks[1] nao
    # existe quando len(chunks) == 2 (era o IndexError antigo).
    if len(chunks) >= 2 and len(chunks[0]) < min_tail:
        primeiro = chunks.pop(0)
        chunks[0][:0] = primeiro

    return [" ".join(c) for c in chunks if c]


# ---------------------------------------------------------------- taxonomia
def preparar_taxonomia(args):
    tax, docs_files, saida_dir, limite, holdout_1_em, min_palavras = args
    saida = Path(saida_dir)
    treino_path = saida / f"{tax}_treino.txt"
    holdout_path = saida / f"{tax}_holdout.txt"
    amostra_path = saida / f"amostra_{tax}.txt"

    vistos = set()
    stats = {
        "taxonomia": tax,
        "arquivos": len(docs_files),
        "docs_lidos": 0, "docs_duplicados": 0, "docs_curtos": 0,
        "docs_kept": 0, "chunks": 0, "chunks_holdout": 0,
        "palavras_docs_kept": 0, "palavras_chunks": 0,
        "palavras_descartadas_tail": 0,
    }

    with open(treino_path, "w", encoding="utf-8") as ftr, \
         open(holdout_path, "w", encoding="utf-8") as fho, \
         open(amostra_path, "w", encoding="utf-8") as fam:
        indice_chunk = 0
        for docs_file in docs_files:
            with open(docs_file, encoding="utf-8", errors="replace") as f:
                for linha in f:
                    doc = linha.rstrip("\n")
                    if not doc:
                        continue
                    stats["docs_lidos"] += 1
                    texto = doc.replace(SEP_PARA, " ")
                    n = len(texto.split())
                    if n < min_palavras:
                        stats["docs_curtos"] += 1
                        continue
                    h = hashlib.blake2b(texto.encode("utf-8"), digest_size=16).digest()
                    if h in vistos:
                        stats["docs_duplicados"] += 1
                        continue
                    vistos.add(h)
                    stats["docs_kept"] += 1
                    stats["palavras_docs_kept"] += n
                    for chunk in dividir_chunks(doc, limite):
                        indice_chunk += 1
                        if holdout_1_em > 0 and indice_chunk % holdout_1_em == 0:
                            fho.write(chunk + "\n")
                            stats["chunks_holdout"] += 1
                        else:
                            ftr.write(chunk + "\n")
                            stats["chunks"] += 1
                            if stats["chunks"] <= 100:
                                fam.write(chunk + "\n")
                        stats["palavras_chunks"] += len(chunk.split())

    stats["treino_path"] = str(treino_path)
    stats["holdout_path"] = str(holdout_path)
    stats["amostra_path"] = str(amostra_path)
    stats["treino_sha256"] = _sha256(treino_path)
    stats["holdout_sha256"] = _sha256(holdout_path)
    return stats


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def contar_docs(args):
    """Reconta docs/palavras de um .docs.txt ja extraido (modo reuse)."""
    caminho, min_palavras = args
    docs = curtos = palavras = 0
    with open(caminho, encoding="utf-8", errors="replace") as f:
        for linha in f:
            if not linha.strip():
                continue
            docs += 1
            n = len(linha.split())
            palavras += n
            if n < min_palavras:
                curtos += 1
    return {"docs_ok": docs, "docs_curtos": curtos, "palavras_ok": palavras}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carolina-dir", default="dados/corpus_carolina")
    ap.add_argument("--saida-dir", default="dados/corpus_carolina/texto")
    ap.add_argument("--taxonomias", default="wik,leg,jud,uni,soc,pub")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limite-palavras-chunk", type=int, default=120)
    ap.add_argument("--holdout-1-em", type=int, default=1000)
    ap.add_argument("--min-palavras-doc", type=int, default=10)
    ap.add_argument("--docs-tmp", default=None,
                    help="reaproveita um diretorio de .docs.txt ja extraido "
                         "(pula a fase 1 e apenas reconta)")
    args = ap.parse_args()

    raiz = Path(args.carolina_dir) / "corpus"
    saida = Path(args.saida_dir)
    saida.mkdir(parents=True, exist_ok=True)

    mapa = {
        "wik": "wikis", "leg": "legislative_branch", "jud": "judicial_branch",
        "uni": "university_domains", "soc": "social_media",
        "pub": "public_domain_works",
    }
    taxonomias = [t for t in args.taxonomias.split(",") if t]

    if args.docs_tmp:
        tmp_root = Path(args.docs_tmp).resolve()
        if not tmp_root.is_dir():
            raise SystemExit(f"--docs-tmp inexistente: {tmp_root}")
    else:
        tmp_root = Path(tempfile.mkdtemp(prefix="carolina_docs_"))
    jobs = []
    for tax in taxonomias:
        pasta = raiz / mapa[tax]
        if not pasta.is_dir():
            print(f"AVISO: taxonomia ausente: {pasta}", file=sys.stderr)
            continue
        outdir = tmp_root / tax
        outdir.mkdir(parents=True, exist_ok=True)
        for xml in sorted(pasta.rglob("*.xml.gz")):
            rel = xml.relative_to(pasta).as_posix().replace("/", "__")
            jobs.append((str(xml), str(outdir / (rel + ".docs.txt")),
                         args.min_palavras_doc))

    extracao = []
    if args.docs_tmp:
        faltando = [Path(out).name for _, out, _ in jobs if not Path(out).is_file()]
        if faltando:
            raise SystemExit(
                f"{len(faltando)} docs extraidos ausentes em {tmp_root} "
                f"(ex.: {faltando[:3]}); rode sem --docs-tmp")
        print(f"[1/2] reaproveitando {len(jobs)} docs ja extraidos em {tmp_root}")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(contar_docs, (out, args.min_palavras_doc)): out
                    for _, out, _ in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                extracao.append(fut.result())
                if i % 50 == 0 or i == len(jobs):
                    ok = sum(x.get("docs_ok", 0) for x in extracao)
                    pal = sum(x.get("palavras_ok", 0) for x in extracao)
                    print(f"    {i}/{len(jobs)} arquivos | docs={ok:,} palavras={pal:,}")
    else:
        print(f"[1/2] extraindo {len(jobs)} arquivos com {args.workers} workers...")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(extrair_arquivo, j): j for j in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                extracao.append(r)
                if i % 25 == 0 or i == len(jobs):
                    ok = sum(x.get("docs_ok", 0) for x in extracao)
                    pal = sum(x.get("palavras_ok", 0) for x in extracao)
                    print(f"    {i}/{len(jobs)} arquivos | docs={ok:,} palavras={pal:,}")

    erros = [x for x in extracao if "erro" in x]
    if erros:
        print(json.dumps(erros, ensure_ascii=False, indent=2))
        raise SystemExit("falha na extracao")

    print("[2/2] dedup + chunk + holdout por taxonomia...")
    resultados = []
    with ProcessPoolExecutor(max_workers=min(len(taxonomias), args.workers)) as ex:
        futs = {}
        for tax in taxonomias:
            docs_files = sorted(str(p) for p in (tmp_root / tax).glob("*.docs.txt"))
            if not docs_files:
                continue
            futs[ex.submit(preparar_taxonomia, (
                tax, docs_files, str(saida), args.limite_palavras_chunk,
                args.holdout_1_em, args.min_palavras_doc))] = tax
        for fut in as_completed(futs):
            tax = futs[fut]
            r = fut.result()
            resultados.append(r)
            print(f"    {tax}: docs={r['docs_kept']:,} dup={r['docs_duplicados']:,} "
                  f"chunks={r['chunks']:,} holdout={r['chunks_holdout']:,} "
                  f"palavras={r['palavras_chunks']:,}")

    meta = {
        "carolina_dir": str(Path(args.carolina_dir).resolve()),
        "limite_palavras_chunk": args.limite_palavras_chunk,
        "holdout_1_em": args.holdout_1_em,
        "min_palavras_doc": args.min_palavras_doc,
        "docs_tmp": str(tmp_root),
        "docs_reaproveitados": bool(args.docs_tmp),
        "taxonomias": sorted(resultados, key=lambda r: r["taxonomia"]),
        "extracao": {
            "arquivos": len(extracao),
            "docs_ok": sum(x.get("docs_ok", 0) for x in extracao),
            "docs_curtos": sum(x.get("docs_curtos", 0) for x in extracao),
            "palavras_ok": sum(x.get("palavras_ok", 0) for x in extracao),
        },
    }
    (saida / "stats.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(f"stats: {saida / 'stats.json'}")
    if args.docs_tmp:
        print(f"docs reaproveitados de: {tmp_root}")
    else:
        print(f"temp de docs: {tmp_root} (pode apagar)")


if __name__ == "__main__":
    main()
