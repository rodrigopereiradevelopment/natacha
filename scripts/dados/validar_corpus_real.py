#!/usr/bin/env python3
# scripts/dados/validar_corpus_real.py
"""Conta documentos/linhas/palavras do corpus real (Parquet) e do sintético,
extrai amostra de linhas não vazias com reservoir sampling (seed fixa) e
grava o texto real em streaming para permitir a contagem de tokens bpe_v2.

Não altera o corpus bruto nem o limpo.  Saídas ficam em dados/corpus_real/.

Uso:
  python3 scripts/dados/validar_corpus_real.py \
      --real-dir dados/corpus_real/data \
      --sintetico-dir /tmp/opencode/madras1_synthetic/data \
      --texto-saida /tmp/opencode/corpus_real_texto.txt \
      --amostra dados/corpus_real/amostra_100_seed42.txt \
      --saida-json dados/corpus_real/validacao/contagens.json \
      --n-amostra 100 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq


def arquivos_parquet(diretorio: Path) -> list[Path]:
    arquivos = sorted(diretorio.glob("*.parquet"))
    if not arquivos:
        raise FileNotFoundError(f"nenhum .parquet em {diretorio}")
    return arquivos


def processar(
    arquivos: list[Path],
    *,
    texto_saida: Path | None,
    n_amostra: int,
    seed: int,
    rotulo: str,
) -> dict:
    """Percorre os Parquet em streaming e devolve as contagens.

    A definição de linha não vazia é ``linha.strip() != ""`` (a mesma usada no
    script de limpeza).  O texto é escrito exatamente como no extrator original
    (texto + "\\n" se não terminar em newline), para que o medidor C++ veja o
    mesmo fluxo.
    """
    rng = random.Random(seed)
    reservatorio: list[tuple[int, str]] = []
    linhas_nao_vazias = 0
    palavras = 0
    docs_total = 0
    docs_nao_vazios = 0
    fontes: Counter[str] = Counter()
    subsets: Counter[str] = Counter()
    por_arquivo: list[dict] = []

    fout = None
    if texto_saida is not None:
        texto_saida.parent.mkdir(parents=True, exist_ok=True)
        fout = open(texto_saida, "w", encoding="utf-8", newline="")

    try:
        for path in arquivos:
            pf = pq.ParquetFile(path)
            rows_arquivo = pf.metadata.num_rows
            docs_total += rows_arquivo
            linhas_arquivo = 0
            palavras_arquivo = 0
            docs_nao_vazios_arquivo = 0

            for batch in pf.iter_batches(
                columns=["text", "source", "subset"], batch_size=20000
            ):
                textos = batch.column("text").to_pylist()
                srcs = batch.column("source").to_pylist()
                subs = batch.column("subset").to_pylist()
                fontes.update(str(s) for s in srcs)
                subsets.update(str(s) for s in subs)

                for texto, src in zip(textos, srcs):
                    if texto is None:
                        texto = ""
                    if texto.strip():
                        docs_nao_vazios += 1
                        docs_nao_vazios_arquivo += 1

                    if fout is not None:
                        fout.write(texto)
                        if not texto.endswith("\n"):
                            fout.write("\n")

                    # C++ std::getline divide por '\n'; strip remove o '\r'
                    # final e espaços, igual ao critério de linha não vazia.
                    for linha in texto.split("\n"):
                        t = linha.strip()
                        if not t:
                            continue
                        linhas_nao_vazias += 1
                        linhas_arquivo += 1
                        n_palavras = len(t.split())
                        palavras += n_palavras
                        palavras_arquivo += n_palavras

                        if n_amostra > 0:
                            if len(reservatorio) < n_amostra:
                                reservatorio.append(
                                    (linhas_nao_vazias, t)
                                )
                            else:
                                j = rng.randrange(linhas_nao_vazias)
                                if j < n_amostra:
                                    reservatorio[j] = (linhas_nao_vazias, t)

            por_arquivo.append(
                {
                    "arquivo": path.name,
                    "rows": rows_arquivo,
                    "docs_nao_vazios": docs_nao_vazios_arquivo,
                    "linhas_nao_vazias": linhas_arquivo,
                    "palavras": palavras_arquivo,
                }
            )
            print(
                f"[{rotulo}] {path.name}: rows={rows_arquivo:,} "
                f"linhas={linhas_arquivo:,} palavras={palavras_arquivo:,}",
                flush=True,
            )
    finally:
        if fout is not None:
            fout.close()

    reservatorio.sort(key=lambda x: x[0])
    return {
        "rotulo": rotulo,
        "arquivos": por_arquivo,
        "n_arquivos": len(arquivos),
        "docs_total": docs_total,
        "docs_nao_vazios": docs_nao_vazios,
        "linhas_nao_vazias": linhas_nao_vazias,
        "palavras": palavras,
        "fontes": dict(fontes),
        "subsets": dict(subsets),
        "amostra_seed": seed,
        "amostra_n": len(reservatorio),
        "amostra": reservatorio,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", type=Path, default=Path("dados/corpus_real/data"))
    ap.add_argument("--sintetico-dir", type=Path, default=None,
                    help="diretório com os Parquet sintéticos (14-17).")
    ap.add_argument("--texto-saida", type=Path, default=None,
                    help="arquivo texto do corpus real (streaming).")
    ap.add_argument("--amostra", type=Path,
                    default=Path("dados/corpus_real/amostra_100_seed42.txt"))
    ap.add_argument("--saida-json", type=Path,
                    default=Path("dados/corpus_real/validacao/contagens.json"))
    ap.add_argument("--n-amostra", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    real = processar(
        arquivos_parquet(args.real_dir),
        texto_saida=args.texto_saida,
        n_amostra=args.n_amostra,
        seed=args.seed,
        rotulo="real",
    )

    # Grava a amostra (só o texto, uma linha por linha) em ordem de corpus.
    args.amostra.parent.mkdir(parents=True, exist_ok=True)
    with open(args.amostra, "w", encoding="utf-8", newline="\n") as out:
        for _, linha in real["amostra"]:
            out.write(linha + "\n")
    real.pop("amostra")

    saida = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "definicao_linha_nao_vazia": "linha.strip() != ''",
        "real": real,
    }

    if args.sintetico_dir is not None:
        sint = processar(
            arquivos_parquet(args.sintetico_dir),
            texto_saida=None,
            n_amostra=0,
            seed=args.seed,
            rotulo="sintetico",
        )
        sint.pop("amostra", None)
        saida["sintetico"] = sint

    args.saida_json.parent.mkdir(parents=True, exist_ok=True)
    args.saida_json.write_text(
        json.dumps(saida, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[validar] JSON: {args.saida_json}", flush=True)
    print(f"[validar] amostra: {args.amostra}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
