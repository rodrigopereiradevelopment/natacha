#!/usr/bin/env python3
# scripts/dados/extrair_gigaverbo_fase6.py
# Extrai uma amostra de língua geral do GigaVerbo, com limite em palavras.
# Não altera o texto (sem remoção de acento, sem capitalização).
# Uso: python3 scripts/dados/extrair_gigaverbo_fase6.py --meta 10000000
#
# Melhorias v-fase7 (conforme dicas de qualidade):
#   - Quebra cada documento em parágrafos antes de filtrar, em vez de
#     descartar o documento inteiro quando excede max_palavras.
#   - Conta e reporta o motivo de cada rejeicao (tamanho, padrao_lixo,
#     palavra_longa, maiusculas).
#   - Flag --debug salva um log detalhado dos blocos rejeitados.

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

# ---------------------------------------------------------------------------
# Filtro de forma (qualidade relativa, nao de idioma)
# ---------------------------------------------------------------------------
DEFAULT_MIN_PALAVRAS = 25
DEFAULT_MAX_PALAVRAS = 220
MAX_PALAVRAS_LONGA = 20  # palavra acima disso e considerada corrompida/lixo


def dividir_em_paragrafos(texto: str) -> list[str]:
    """Divide um documento em paragrafos.

    Tenta separar por linha vazia (\\n\\n). Se nao houver, usa linhas
    individuais, agrupando linhas curtas em blocos quando possivel.
    Retorna lista de strings ja stripadas e nao vazias.
    """
    texto = texto.strip()
    if not texto:
        return []

    # Tentativa 1: paragrafos separados por linha vazia
    partes = re.split(r"\n\s*\n", texto)
    paragrafos = [p.strip() for p in partes if p.strip()]
    if len(paragrafos) > 1:
        return paragrafos

    # Tentativa 2: apenas linhas — agrupamos linhas curtas consecutivas
    linhas = [l.strip() for l in texto.split("\n") if l.strip()]
    if not linhas:
        return []

    # Se houver poucas linhas, cada linha vira um paragrafo candidato
    if len(linhas) <= 3:
        return linhas

    # Agrupa linhas curtas em blocos de ate ~max_palavras palavras
    blocos: list[str] = []
    atual: list[str] = []
    atual_palavras = 0

    for linha in linhas:
        n_linha = len(linha.split())
        if atual and atual_palavras + n_linha > DEFAULT_MAX_PALAVRAS:
            blocos.append(" ".join(atual))
            atual = [linha]
            atual_palavras = n_linha
        else:
            atual.append(linha)
            atual_palavras += n_linha

    if atual:
        blocos.append(" ".join(atual))

    return [b for b in blocos if b.strip()]


def classificar_rejeicao(texto: str, min_palavras: int, max_palavras: int) -> str | None:
    """Retorna o motivo da rejeicao ou None se o bloco for valido.

    Motivos:
      - padrao_lixo: lista numerada, URL, sem ponto final
      - tamanho:   n palavras fora de [min_palavras, max_palavras]
      - palavra_longa: palavra acima de MAX_PALAVRAS_LONGA caracteres
      - maiusculas: mais de 30% das letras em caixa alta
    """
    # Padroes de lixo sao verificados primeiro: mesmo um texto curto que seja
    # lista numerada ou URL deve ser identificado como tal (ajuda no debug).
    if re.match(r"^\s*\d+[\.\)]\s", texto):
        return "padrao_lixo"
    if re.search(r"https?://|www\.", texto):
        return "padrao_lixo"
    if "." not in texto:
        return "padrao_lixo"

    palavras = texto.split()
    n = len(palavras)

    if n < min_palavras or n > max_palavras:
        return "tamanho"

    if any(len(p) >= MAX_PALAVRAS_LONGA for p in palavras):
        return "palavra_longa"

    letras = [c for c in texto if c.isalpha()]
    if letras and sum(c.isupper() for c in letras) / len(letras) > 0.3:
        return "maiusculas"

    return None


def bloco_valido(texto: str, min_palavras: int, max_palavras: int) -> bool:
    """Filtro de forma. Nao é filtro de qualidade nem de idioma."""
    return classificar_rejeicao(texto, min_palavras, max_palavras) is None


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------
def main(
    meta_palavras: int,
    saida: Path | None = None,
    min_palavras: int = DEFAULT_MIN_PALAVRAS,
    max_palavras: int = DEFAULT_MAX_PALAVRAS,
    debug: bool = False,
    debug_path: Path | None = None,
):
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
    motivos: dict[str, int] = {}
    debug_registros: list[dict] = []

    with open(saida_txt_temp, "w", encoding="utf-8") as f:
        for exemplo in ds:
            lidos += 1
            texto_bruto = (exemplo.get("text") or "").strip()
            if not texto_bruto:
                continue

            # Quebra o documento em paragrafos e avalia cada um
            paragrafos = dividir_em_paragrafos(texto_bruto)
            for paragrafo in paragrafos:
                motivo = classificar_rejeicao(paragrafo, min_palavras, max_palavras)
                if motivo is not None:
                    motivos[motivo] = motivos.get(motivo, 0) + 1
                    if debug:
                        debug_registros.append(
                            {
                                "motivo": motivo,
                                "palavras": len(paragrafo.split()),
                                "trecho": paragrafo[:200],
                            }
                        )
                    continue

                escrito = paragrafo + "\n\n"
                f.write(escrito)
                hash_sha.update(escrito.encode("utf-8"))
                total_palavras += len(paragrafo.split())
                blocos_aceitos += 1
                if total_palavras >= meta_palavras:
                    break
                if blocos_aceitos % 10_000 == 0:
                    print(
                        f"blocos={blocos_aceitos:,} palavras={total_palavras:,} "
                        f"documentos_lidos={lidos:,}"
                    )

            if total_palavras >= meta_palavras:
                break

    # Log de rejeicoes (debug)
    if debug:
        dp = debug_path if debug_path else saida_dir / (saida_txt.stem + ".rejeicoes.jsonl")
        with open(dp, "w", encoding="utf-8") as f:
            for reg in debug_registros:
                f.write(json.dumps(reg, ensure_ascii=False) + "\n")
        print(f"\nLog de rejeicoes salvo em: {dp} ({len(debug_registros)} registros)")

    meta = {
        "dataset": DATASET,
        "split": SPLIT,
        "seed": SEED,
        "buffer_shuffle": BUFFER,
        "filtro": "bloco_valido v-fase7 (forma apenas, por paragrafo)",
        "min_palavras": min_palavras,
        "max_palavras": max_palavras,
        "meta_palavras": meta_palavras,
        "palavras_escritas": total_palavras,
        "blocos_aceitos": blocos_aceitos,
        "documentos_lidos": lidos,
        "rejeicoes_por_motivo": motivos,
        "total_rejeitados": sum(motivos.values()),
        "sha256_conteudo": hash_sha.hexdigest(),
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "licenca": "pendente: licenca por subcorpus (monoHPLT, CrawlPT, m-C4) nao registrada",
    }
    saida_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Renomeia o arquivo temporario para o final só após o meta estar gravado
    saida_txt_temp.rename(saida_txt)

    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=int, default=10_000_000, help="Meta de palavras a extrair")
    ap.add_argument(
        "--saida", type=Path, default=None, help="Caminho do arquivo de saida (padrao: gigaverbo_amostra.txt)"
    )
    ap.add_argument(
        "--min-palavras", type=int, default=DEFAULT_MIN_PALAVRAS, help="Minimo de palavras por paragrafo"
    )
    ap.add_argument(
        "--max-palavras", type=int, default=DEFAULT_MAX_PALAVRAS, help="Maximo de palavras por paragrafo"
    )
    ap.add_argument(
        "--debug", action="store_true", default=False, help="Salva log detalhado de rejeicoes"
    )
    ap.add_argument(
        "--debug-path", type=Path, default=None, help="Caminho do arquivo de log de rejeicoes (padrao: <saida>.rejeicoes.jsonl)"
    )
    args = ap.parse_args()
    main(
        args.meta,
        args.saida,
        args.min_palavras,
        args.max_palavras,
        args.debug,
        args.debug_path,
    )
