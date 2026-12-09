#!/usr/bin/env python3
# scripts/dados/juntar_limpos_ate_1b.py
#
# Junta os arquivos limpos existentes e conta o total de palavras.
# Lê linha por linha sem buffer de string crescente (evita O(n²)).
#
# Uso:
#   python3 scripts/dados/juntar_limpos_ate_1b.py

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

SAIDA_DIR = Path("dados/embeddings/limpo")
SAIDA_FINAL = SAIDA_DIR / "gigaverbo_1b_limpo_final.txt"
META = 1_000_000_000

ARQUIVOS_LIMPOS = [
    SAIDA_DIR / "gigaverbo_1b_limpo.txt",                       # bruta 1: 408,5M
    SAIDA_DIR / "gigaverbo_1b_bruto_extra_limpo.txt",           # bruta extra: 560,2M
    SAIDA_DIR / "gigaverbo_1b_bruto_final_limpo.txt",           # bruta final: 37,3M
]


def juntar_e_contar(arquivos: list[Path], saida: Path) -> tuple[int, str]:
    """Lê cada arquivo linha por linha, escreve no saída e conta palavras + SHA-256."""
    total_palavras = 0
    hash_final = hashlib.sha256()

    with open(saida, "w", encoding="utf-8") as f_out:
        for arq in arquivos:
            if not arq.is_file():
                print(f"AVISO: arquivo não encontrado, pulando: {arq}")
                continue
            print(f"Anexando: {arq.name}")
            with open(arq, "r", encoding="utf-8") as f_in:
                for linha in f_in:
                    bloco = linha.strip()
                    if bloco:
                        n = len(bloco.split())
                        total_palavras += n
                        hash_final.update((bloco + "\n\n").encode("utf-8"))
                        f_out.write(bloco + "\n\n")

    return total_palavras, hash_final.hexdigest()


def main():
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)

    print("Juntando arquivos limpos...")
    total_palavras, sha256 = juntar_e_contar(ARQUIVOS_LIMPOS, SAIDA_FINAL)

    print("\n" + "=" * 60)
    print("RESUMO")
    print("=" * 60)
    print(f"Arquivo final: {SAIDA_FINAL}")
    print(f"Total de palavras limpas: {total_palavras:,}")
    print(f"Meta: {META:,}")
    print(f"Falta: {max(META - total_palavras, 0):,} palavras")
    print(f"Meta atingida: {'SIM' if total_palavras >= META else 'NAO'}")
    print(f"SHA-256: {sha256}")

    meta = {
        "arquivos_originais": [str(a) for a in ARQUIVOS_LIMPOS],
        "saida_final": str(SAIDA_FINAL),
        "total_palavras_limpas": total_palavras,
        "meta_palavras": META,
        "meta_atingida": total_palavras >= META,
        "sha256_conteudo": sha256,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "licenca": "pendente: licenca por subcorpus (monoHPLT, CrawlPT, m-C4) nao registrada",
        "detalhes": {
            str(a.name): sum(len(bloco.split()) for bloco in open(a, "r", encoding="utf-8").read().split("\n\n") if bloco.strip())
            for a in ARQUIVOS_LIMPOS if a.is_file()
        },
    }
    meta_path = SAIDA_FINAL.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Meta salvo em: {meta_path}")

    if total_palavras >= META:
        print("\n✅ 1B de palavras limpas atingido! Pronto para o treino com CUDA.")
    else:
        print(f"\n⚠️  Ainda faltam {META - total_palavras:,} palavras limpas.")


if __name__ == "__main__":
    main()
