#!/usr/bin/env python3
# scripts/dados/completar_1b_etapa2.py
#
# Completa o arquivo gigaverbo_1b.txt ate 1B de palavras via streaming do
# GigaVerbo (Hugging Face TucanoBR/GigaVerbo).
#
# Pressupoe que a etapa 1 (arquivo local de 135M brutos) ja foi processada
# e que gigaverbo_1b.txt ja existe com as palavras ja aceitas.
#
# Uso:
#   nohup python3 scripts/dados/completar_1b_etapa2.py > /tmp/completar_1b.log 2>&1 &
#
# Retomada:
#   Se cair, rode novamente. Ele conta palavras existentes e continua de onde
#   parou (usa o checkpoint do extrair_gigaverbo_fase6_1b.py).

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extrair_gigaverbo_fase6_1b import (  # noqa: E402
    main as extrair_main,
)

SAIDA_DIR = Path("dados/embeddings/original/gigaverbo_fase6")
SAIDA_PRINCIPAL = SAIDA_DIR / "gigaverbo_1b.txt"
ETAPA2 = SAIDA_DIR / "gigaverbo_1b_etapa2.txt"
META = 1_000_000_000


def contar_palavras_arquivo(caminho: Path) -> int:
    if not caminho.is_file():
        return 0
    total = 0
    with open(caminho, "r", encoding="utf-8") as f:
        buffer = ""
        for linha in f:
            buffer += linha
            if "\n\n" in buffer:
                partes = buffer.split("\n\n")
                buffer = partes.pop()  # ultimo pedaço pode estar incompleto
                for bloco in partes:
                    if bloco.strip():
                        total += len(bloco.strip().split())
        # processa o restante do buffer
        if buffer.strip():
            total += len(buffer.strip().split())
    return total


def main():
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)

    ja_escritas = contar_palavras_arquivo(SAIDA_PRINCIPAL)
    falta = META - ja_escritas

    print(f"Palavras ja escritas em {SAIDA_PRINCIPAL}: {ja_escritas:,}")
    print(f"Meta: {META:,}")
    print(f"Falta via streaming: {falta:,}")

    if falta <= 0:
        print("Meta ja atingida. Finalizando.")
        return

    print(f"Iniciando streaming para completar {falta:,} palavras...")
    print("Isso pode levar varias horas. Acompanhe pelo log.")

    extrair_main(
        meta_palavras=falta,
        saida=ETAPA2,
        min_palavras=25,
        max_palavras=220,
        max_len_palavra=30,
        debug=False,
        debug_path=None,
        checkpoint_interval=10_000,
        resume=False,
        espaco_minimo_gb=15.0,
    )

    # Concatena etapa2 no principal
    print("Concatenando etapa de streaming ao arquivo final...")
    with open(ETAPA2, "r", encoding="utf-8") as f_et2, open(
        SAIDA_PRINCIPAL, "a", encoding="utf-8"
    ) as f_final:
        for linha in f_et2:
            f_final.write(linha)

    # Conta palavras finais e gera meta
    total_final = contar_palavras_arquivo(SAIDA_PRINCIPAL)

    hash_final = hashlib.sha256()
    with open(SAIDA_PRINCIPAL, "r", encoding="utf-8") as f:
        for bloco in f.read().split("\n\n"):
            if bloco.strip():
                hash_final.update((bloco.strip() + "\n\n").encode("utf-8"))

    meta = {
        "etapa1_local": "dados/embeddings/original/gigaverbo_fase6/gigaverbo_135M_bruto.txt",
        "etapa2_streaming": str(ETAPA2),
        "saida_final": str(SAIDA_PRINCIPAL),
        "filtro": "bloco_valido v-fase7-1b (por paragrafo, local + streaming)",
        "min_palavras": 25,
        "max_palavras": 220,
        "max_len_palavra": 30,
        "meta_palavras": META,
        "palavras_escritas": total_final,
        "meta_atingida": total_final >= META,
        "sha256_conteudo": hash_final.hexdigest(),
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "licenca": "pendente: licenca por subcorpus (monoHPLT, CrawlPT, m-C4) nao registrada",
    }
    meta_path = SAIDA_PRINCIPAL.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print("CONCLUSAO")
    print("=" * 60)
    print(f"Arquivo final: {SAIDA_PRINCIPAL}")
    print(f"Palavras escritas: {total_final:,} / {META:,}")
    print(f"Meta atingida: {'SIM' if total_final >= META else 'NAO'}")
    print(f"SHA-256: {hash_final.hexdigest()}")
    print(f"Meta salvo em: {meta_path}")


if __name__ == "__main__":
    main()
