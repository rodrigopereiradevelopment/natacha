#!/usr/bin/env python3
# scripts/dados/completar_gigaverbo_ate_1b.py
#
# Aproveita o arquivo gigaverbo_135M_bruto.txt ja baixado localmente,
# aplica o filtro de forma da v-fase7-1b (quebra por paragrafo + rejeicoes)
# e, se faltar palavras para a meta (1B), completa com streaming do
# GigaVerbo via extrair_gigaverbo_fase6_1b.py.
#
# Uso:
#   python3 scripts/dados/completar_gigaverbo_ate_1b.py \
#       --meta 1000000000 \
#       --saida dados/embeddings/original/gigaverbo_fase6/gigaverbo_1b.txt
#
# Retomada:
#   Se o processo cair apos a etapa local, rode novamente com --resume
#   para pular a etapa local e continuar o streaming de onde parou.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

# Importa funcoes do filtro da v-fase7-1b (nao altera esse arquivo)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extrair_gigaverbo_fase6_1b import (  # noqa: E402
    dividir_em_paragrafos,
    classificar_rejeicao,
    DEFAULT_MIN_PALAVRAS,
    DEFAULT_MAX_PALAVRAS,
    DEFAULT_MAX_LEN_PALAVRA,
    main as extrair_main,
)

ARQUIVO_BRUTO_PADRAO = Path(
    "dados/embeddings/original/gigaverbo_fase6/gigaverbo_135M_bruto.txt"
)
SAIDA_DIR = Path("dados/embeddings/original/gigaverbo_fase6")
SAIDA_PADRAO = SAIDA_DIR / "gigaverbo_1b.txt"
ETAPA2_PADRAO = SAIDA_DIR / "gigaverbo_1b_etapa2.txt"
META_PADRAO = 1_000_000_000


def espaco_livre_gb(caminho: Path) -> float:
    try:
        uso = shutil.disk_usage(str(caminho))
        return uso.free / (1024**3)
    except OSError:
        return float("inf")


def contar_palavras_arquivo(caminho: Path) -> int:
    """Conta palavras lendo por partes, sem carregar tudo na memoria."""
    if not caminho.is_file():
        return 0
    total = 0
    with open(caminho, "r", encoding="utf-8") as f:
        buffer = ""
        for linha in f:
            buffer += linha
            if "\n\n" in buffer:
                partes = buffer.split("\n\n")
                buffer = partes.pop()
                for bloco in partes:
                    if bloco.strip():
                        total += len(bloco.strip().split())
        if buffer.strip():
            total += len(buffer.strip().split())
    return total


def processar_arquivo_local(
    caminho_bruto: Path,
    caminho_saida: Path,
    min_palavras: int,
    max_palavras: int,
    max_len_palavra: int,
    resume: bool = False,
) -> dict:
    """Lê o arquivo bruto local, divide em paragrafos, filtra e escreve."""
    modo = "a" if resume and caminho_saida.is_file() else "w"

    estat = {
        "blocos_lidos": 0,
        "blocos_aceitos": 0,
        "palavras_aceitas": 0,
        "rejeicoes_por_motivo": {},
        "total_rejeitados": 0,
    }

    hash_sha = hashlib.sha256()

    with open(caminho_bruto, "r", encoding="utf-8") as f_in, open(
        caminho_saida, modo, encoding="utf-8"
    ) as f_out:
        for linha in f_in:
            texto_bruto = linha.strip()
            estat["blocos_lidos"] += 1
            if not texto_bruto:
                continue

            paragrafos = dividir_em_paragrafos(texto_bruto)
            for paragrafo in paragrafos:
                motivo = classificar_rejeicao(
                    paragrafo, min_palavras, max_palavras, max_len_palavra
                )
                if motivo is not None:
                    estat["rejeicoes_por_motivo"][motivo] = (
                        estat["rejeicoes_por_motivo"].get(motivo, 0) + 1
                    )
                    estat["total_rejeitados"] += 1
                    continue

                escrito = paragrafo + "\n\n"
                f_out.write(escrito)
                hash_sha.update(escrito.encode("utf-8"))
                n_palavras = len(paragrafo.split())
                estat["palavras_aceitas"] += n_palavras
                estat["blocos_aceitos"] += 1

                if estat["blocos_aceitos"] % 50_000 == 0:
                    print(
                        f"  local: aceitos={estat['blocos_aceitos']:,} "
                        f"palavras={estat['palavras_aceitas']:,} "
                        f"linhas_lidas={estat['blocos_lidos']:,}"
                    )

    estat["sha256_local"] = hash_sha.hexdigest()
    return estat


def main(
    meta_palavras: int,
    saida: Path,
    arquivo_bruto: Path,
    etapa2: Path,
    min_palavras: int,
    max_palavras: int,
    max_len_palavra: int,
    resume: bool,
    espaco_minimo_gb: float,
    debug: bool = False,
):
    saida.parent.mkdir(parents=True, exist_ok=True)

    livre_gb = espaco_livre_gb(saida.parent)
    if livre_gb < espaco_minimo_gb:
        print(
            f"AVISO: espaco livre ({livre_gb:.1f} GB) abaixo do minimo "
            f"({espaco_minimo_gb} GB) em {saida.parent}", file=sys.stderr
        )
        resp = input("Continuar mesmo assim? (s/N): ").strip().lower()
        if resp != "s":
            print("Abortado pelo usuario.")
            sys.exit(1)

    # ------------------------------------------------------------------
    # ETAPA 1: processar arquivo local bruto
    # ------------------------------------------------------------------
    palavras_ja_escritas = 0
    estat_local = {
        "blocos_lidos": 0,
        "blocos_aceitos": 0,
        "palavras_aceitas": 0,
        "rejeicoes_por_motivo": {},
        "total_rejeitados": 0,
        "sha256_local": "",
    }

    if arquivo_bruto.is_file():
        print(f"[1/2] Processando arquivo local: {arquivo_bruto}")
        print(f"  Tamanho: {arquivo_bruto.stat().st_size / (1024**3):.2f} GB")
        estat_local = processar_arquivo_local(
            arquivo_bruto,
            saida,
            min_palavras,
            max_palavras,
            max_len_palavra,
            resume=resume,
        )
        palavras_ja_escritas = estat_local["palavras_aceitas"]
        print(
            f"[1/2] Local concluido: {estat_local['blocos_aceitos']:,} blocos, "
            f"{palavras_ja_escritas:,} palavras aceitas"
        )
        print(f"  Rejeicoes: {estat_local['rejeicoes_por_motivo']}")
    else:
        print(
            f"[1/2] Arquivo local nao encontrado: {arquivo_bruto}. "
            "Pulando para streaming.",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # ETAPA 2: completar com streaming se faltar palavras
    # ------------------------------------------------------------------
    falta = meta_palavras - palavras_ja_escritas
    if falta > 0:
        print(
            f"[2/2] Falta {falta:,} palavras para atingir {meta_palavras:,}. "
            "Iniciando streaming do GigaVerbo..."
        )
        # Roda o streaming escrevendo em etapa2 (arquivo separado)
        extrair_main(
            meta_palavras=falta,
            saida=etapa2,
            min_palavras=min_palavras,
            max_palavras=max_palavras,
            max_len_palavra=max_len_palavra,
            debug=debug,
            debug_path=None,
            checkpoint_interval=10_000,
            resume=False,
            espaco_minimo_gb=espaco_minimo_gb,
        )

        # Concatena etapa2 no final do arquivo principal
        print("Concatenando etapa de streaming ao arquivo final...")
        with open(etapa2, "r", encoding="utf-8") as f_et2, open(
            saida, "a", encoding="utf-8"
        ) as f_final:
            shutil.copyfileobj(f_et2, f_final)
        palavras_ja_escritas += falta  # aproximacao; o streaming respeita o meta
    else:
        print(
            f"[2/2] Meta ja atingida localmente ({palavras_ja_escritas:,} >= "
            f"{meta_palavras:,}). Nao eh necessario streaming."
        )

    # ------------------------------------------------------------------
    # Meta consolidado
    # ------------------------------------------------------------------
    total_palavras_final = contar_palavras_arquivo(saida)

    hash_final = hashlib.sha256()
    with open(saida, "r", encoding="utf-8") as f:
        buffer = ""
        for linha in f:
            buffer += linha
            if "\n\n" in buffer:
                partes = buffer.split("\n\n")
                buffer = partes.pop()
                for bloco in partes:
                    if bloco.strip():
                        hash_final.update((bloco.strip() + "\n\n").encode("utf-8"))
        if buffer.strip():
            hash_final.update((buffer.strip() + "\n\n").encode("utf-8"))

    meta = {
        "etapa1_local": str(arquivo_bruto),
        "etapa2_streaming": str(etapa2) if falta > 0 else None,
        "saida_final": str(saida),
        "filtro": "bloco_valido v-fase7-1b (por paragrafo, local + streaming)",
        "min_palavras": min_palavras,
        "max_palavras": max_palavras,
        "max_len_palavra": max_len_palavra,
        "meta_palavras": meta_palavras,
        "palavras_escritas": total_palavras_final,
        "meta_atingida": total_palavras_final >= meta_palavras,
        "estatistica_local": estat_local,
        "sha256_conteudo": hash_final.hexdigest(),
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "licenca": "pendente: licenca por subcorpus (monoHPLT, CrawlPT, m-C4) nao registrada",
    }
    meta_path = saida.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print("CONCLUSAO")
    print("=" * 60)
    print(f"Arquivo final: {saida}")
    print(f"Palavras escritas: {total_palavras_final:,} / {meta_palavras:,}")
    print(f"Meta atingida: {'SIM' if meta['meta_atingida'] else 'NAO'}")
    print(f"SHA-256: {hash_final.hexdigest()}")
    print(f"Meta salvo em: {meta_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=int, default=META_PADRAO, help="Meta de palavras")
    ap.add_argument(
        "--saida", type=Path, default=SAIDA_PADRAO, help="Arquivo de saida final"
    )
    ap.add_argument(
        "--bruto", type=Path, default=ARQUIVO_BRUTO_PADRAO, help="Arquivo bruto local"
    )
    ap.add_argument(
        "--etapa2", type=Path, default=ETAPA2_PADRAO, help="Arquivo temporario da etapa 2 (streaming)"
    )
    ap.add_argument("--min-palavras", type=int, default=DEFAULT_MIN_PALAVRAS)
    ap.add_argument("--max-palavras", type=int, default=DEFAULT_MAX_PALAVRAS)
    ap.add_argument(
        "--max-len-palavra", type=int, default=DEFAULT_MAX_LEN_PALAVRA
    )
    ap.add_argument(
        "--resume", action="store_true", default=False, help="Retorna a etapa local se ja foi iniciada"
    )
    ap.add_argument(
        "--espaco-minimo-gb", type=float, default=15.0
    )
    ap.add_argument("--debug", action="store_true", default=False)
    args = ap.parse_args()
    main(
        args.meta,
        args.saida,
        args.bruto,
        args.etapa2,
        args.min_palavras,
        args.max_palavras,
        args.max_len_palavra,
        args.resume,
        args.espaco_minimo_gb,
        args.debug,
    )
