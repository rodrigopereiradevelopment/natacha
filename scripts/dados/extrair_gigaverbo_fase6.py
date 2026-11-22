#!/usr/bin/env python3
# scripts/dados/extrair_gigaverbo_fase6.py
# Extrai uma amostra de língua geral do GigaVerbo, com limite em palavras.
# Não altera o texto (sem remoção de acento, sem capitalização).
# Uso: python3 scripts/dados/extrair_gigaverbo_fase6.py --meta 10000000

import argparse
import hashlib
import json
import random
import re
from datetime import datetime
from pathlib import Path

from datasets import load_dataset

DATASET = "TucanoBR/GigaVerbo"
SPLIT = "train"
SEED = 42
BUFFER = 1_000  # embaralhamento local em streaming (reduzido para memória)

SAIDA_DIR = Path("dados/embeddings/original/gigaverbo_fase6")
SAIDA_TXT_PADRAO = SAIDA_DIR / "gigaverbo_amostra.txt"
SAIDA_META_PADRAO = SAIDA_DIR / "gigaverbo_amostra.meta.json"


def bloco_valido(texto: str, min_palavras=40, max_palavras=300) -> bool:
    """Filtro de forma. Não é filtro de qualidade nem de idioma."""
    palavras = texto.split()
    n = len(palavras)
    if n < min_palavras or n > max_palavras:
        return False
    if re.match(r"^\s*\d+[\.\)]\s", texto):           # lista numerada
        return False
    if re.search(r"https?://|www\.", texto):          # URL
        return False
    if '.' not in texto:                              # sem frase completa
        return False
    letras = [c for c in texto if c.isalpha()]
    if letras and sum(c.isupper() for c in letras) / len(letras) > 0.3:
        return False                                  # caixa alta / slogan
    return True


def main(meta_palavras: int, saida: Path | None = None):
    saida_txt = saida if saida else SAIDA_TXT_PADRAO
    saida_dir = saida_txt.parent
    saida_dir.mkdir(parents=True, exist_ok=True)
    saida_txt_temp = saida_dir / (saida_txt.stem + ".parcial.txt")
    saida_meta = saida_dir / (saida_txt.stem + ".meta.json")

    rng = random.Random(SEED)

    ds = load_dataset(DATASET, split=SPLIT, streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=BUFFER)

    total_palavras = 0
    blocos_aceitos = 0
    lidos = 0
    hash_sha = hashlib.sha256()

    with open(saida_txt_temp, "w", encoding="utf-8") as f:
        for exemplo in ds:
            lidos += 1
            texto = (exemplo.get("text") or "").strip()
            if not texto or not bloco_valido(texto):
                continue
            escrito = texto + "\n\n"
            f.write(escrito)
            hash_sha.update(escrito.encode("utf-8"))
            total_palavras += len(texto.split())
            blocos_aceitos += 1
            if total_palavras >= meta_palavras:
                break
            if blocos_aceitos % 10_000 == 0:
                print(f"blocos={blocos_aceitos:,} palavras={total_palavras:,} lidos={lidos:,}")

    meta = {
        "dataset": DATASET,
        "split": SPLIT,
        "seed": SEED,
        "buffer_shuffle": BUFFER,
        "filtro": "bloco_valido v-fase6 (forma apenas)",
        "meta_palavras": meta_palavras,
        "palavras_escritas": total_palavras,
        "blocos_aceitos": blocos_aceitos,
        "exemplos_lidos": lidos,
        "sha256_conteudo": hash_sha.hexdigest(),
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "licenca": "pendente: licenca por subcorpus (monoHPLT, CrawlPT, m-C4) nao registrada",
    }
    saida_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Renomeia o arquivo temporário para o final só após o meta estar gravado
    saida_txt_temp.rename(saida_txt)

    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=int, default=10_000_000)
    ap.add_argument("--saida", type=Path, default=None, help="Caminho do arquivo de saida (padrao: gigaverbo_amostra.txt)")
    args = ap.parse_args()
    main(args.meta, args.saida)