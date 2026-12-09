#!/usr/bin/env python3
# scripts/dados/finalizar_1b_limpo.py
#
# Pipeline final para chegar a 1B de palavras limpas:
# 1. Limpa o arquivo bruto final (100M extras)
# 2. Junta todos os arquivos limpos
# 3. Verifica se atingiu 1B limpo
#
# Uso:
#   python3 scripts/dados/finalizar_1b_limpo.py

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SAIDA_DIR_LIMPO = Path("dados/embeddings/limpo")
SAIDA_DIR_ORIGINAL = Path("dados/embeddings/original/gigaverbo_fase6")

ARQUIVO_BRUTO_FINAL = SAIDA_DIR_ORIGINAL / "gigaverbo_1b_bruto_final.txt"
ARQUIVO_LIMPO_FINAL = SAIDA_DIR_LIMPO / "gigaverbo_1b_bruto_final_limpo.txt"
SAIDA_JUNTA = SAIDA_DIR_LIMPO / "gigaverbo_1b_limpo_final.txt"
META = 1_000_000_000

ARQUIVOS_LIMPOS_EXISTENTES = [
    SAIDA_DIR_LIMPO / "gigaverbo_1b_limpo.txt",
    SAIDA_DIR_LIMPO / "gigaverbo_1b_bruto_extra_limpo.txt",
]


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
                buffer = partes.pop()
                for bloco in partes:
                    if bloco.strip():
                        total += len(bloco.strip().split())
        if buffer.strip():
            total += len(buffer.strip().split())
    return total


def rodar_limpeza(entrada: Path, saida: Path, meta_palavras: int) -> dict:
    """Roda limpar_gigaverbo.py como subprocesso."""
    cmd = [
        sys.executable, "scripts/dados/limpar_gigaverbo.py",
        "--entrada", str(entrada),
        "--saida", str(saida),
        "--meta-palavras", str(meta_palavras),
        "--min-palavras", "10",
        "--max-palavras", "200",
        "--max-densidade-estranha", "0.10",
        "--tamanho-ngrama", "6",
        "--max-repeticoes", "5",
        "--dedup",
    ]
    print(f"Rodando: {' '.join(cmd)}")
    resultado = subprocess.run(cmd, capture_output=True, text=True)
    print(resultado.stdout)
    if resultado.returncode != 0:
        print("ERRO na limpeza:", resultado.stderr)
        sys.exit(1)
    # Lê o meta.json gerado
    meta_path = saida.with_suffix(".meta.json")
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def juntar_arquivos(arquivos: list[Path], saida: Path) -> int:
    """Junta múltiplos arquivos em um só, contando palavras."""
    total = 0
    hash_final = hashlib.sha256()
    with open(saida, "w", encoding="utf-8") as f_out:
        for arq in arquivos:
            if not arq.is_file():
                print(f"AVISO: arquivo não encontrado, pulando: {arq}")
                continue
            print(f"Anexando: {arq.name}")
            with open(arq, "r", encoding="utf-8") as f_in:
                buffer = ""
                for linha in f_in:
                    buffer += linha
                    if "\n\n" in buffer:
                        partes = buffer.split("\n\n")
                        buffer = partes.pop()
                        for bloco in partes:
                            if bloco.strip():
                                n = len(bloco.strip().split())
                                total += n
                                hash_final.update((bloco.strip() + "\n\n").encode("utf-8"))
                                f_out.write(bloco.strip() + "\n\n")
        if buffer.strip():
            n = len(buffer.strip().split())
            total += n
            hash_final.update((buffer.strip() + "\n\n").encode("utf-8"))
            f_out.write(buffer.strip() + "\n\n")
    return total, hash_final.hexdigest()


def main():
    SAIDA_DIR_LIMPO.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Passo 1: limpar o bruto final (100M extras)
    # ------------------------------------------------------------------
    if not ARQUIVO_BRUTO_FINAL.is_file():
        print(f"ERRO: arquivo bruto final não encontrado: {ARQUIVO_BRUTO_FINAL}")
        print("Esperando a extração terminar primeiro.")
        sys.exit(1)

    print(f"[1/3] Limpando arquivo bruto final: {ARQUIVO_BRUTO_FINAL}")
    meta_limpeza = rodar_limpeza(
        ARQUIVO_BRUTO_FINAL,
        ARQUIVO_LIMPO_FINAL,
        meta_palavras=100_000_000,
    )
    palavras_limpas_final = meta_limpeza.get("palavras_limpas", 0)
    print(f"  -> {palavras_limpas_final:,} palavras limpas do bruto final")

    # ------------------------------------------------------------------
    # Passo 2: juntar todos os arquivos limpos
    # ------------------------------------------------------------------
    print("\n[2/3] Juntando todos os arquivos limpos...")
    todos_arquivos = ARQUIVOS_LIMPOS_EXISTENTES + [ARQUIVO_LIMPO_FINAL]
    total_palavras, sha256 = juntar_arquivos(todos_arquivos, SAIDA_JUNTA)

    # ------------------------------------------------------------------
    # Passo 3: verificar se atingiu 1B
    # ------------------------------------------------------------------
    print("\n[3/3] Verificação final")
    print("=" * 60)
    print(f"Arquivo final: {SAIDA_JUNTA}")
    print(f"Total de palavras limpas: {total_palavras:,}")
    print(f"Meta: {META:,}")
    print(f"Falta: {max(META - total_palavras, 0):,} palavras")
    print(f"Meta atingida: {'SIM' if total_palavras >= META else 'NAO'}")
    print(f"SHA-256: {sha256}")

    meta = {
        "arquivos_originais": [str(a) for a in todos_arquivos],
        "saida_final": str(SAIDA_JUNTA),
        "total_palavras_limpas": total_palavras,
        "meta_palavras": META,
        "meta_atingida": total_palavras >= META,
        "sha256_conteudo": sha256,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "licenca": "pendente: licenca por subcorpus (monoHPLT, CrawlPT, m-C4) nao registrada",
        "detalhes": {
            "limpeza_bruta_1": {
                "arquivo": str(ARQUIVOS_LIMPOS_EXISTENTES[0]),
                "palavras": contar_palavras_arquivo(ARQUIVOS_LIMPOS_EXISTENTES[0]),
            },
            "limpeza_bruta_extra": {
                "arquivo": str(ARQUIVOS_LIMPOS_EXISTENTES[1]),
                "palavras": contar_palavras_arquivo(ARQUIVOS_LIMPOS_EXISTENTES[1]),
            },
            "limpeza_bruta_final": {
                "arquivo": str(ARQUIVO_LIMPO_FINAL),
                "palavras": palavras_limpas_final,
            },
        },
    }
    meta_path = SAIDA_JUNTA.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Meta salvo em: {meta_path}")

    if total_palavras >= META:
        print("\n✅ 1B de palavras limpas atingido! Pronto para o treino com CUDA.")
    else:
        print(f"\n⚠️  Ainda faltam {META - total_palavras:,} palavras limpas.")


if __name__ == "__main__":
    main()
