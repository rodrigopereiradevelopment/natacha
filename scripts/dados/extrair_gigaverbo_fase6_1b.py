#!/usr/bin/env python3
# scripts/dados/extrair_gigaverbo_fase6_1b.py
# Extrai uma amostra de língua geral do GigaVerbo, com limite em palavras.
# Versão otimizada para rodadas grandes (ex.: 1B de palavras): checkpoint,
# flush periódico, retomada, checagem de disco e debug opcional.
#
# Não altera o texto (sem remoção de acento, sem capitalização).
#
# Uso:
#   python3 scripts/dados/extrair_gigaverbo_fase6_1b.py --meta 1000000000 \
#       --saida dados/embeddings/original/gigaverbo_fase6/gigaverbo_1b.txt
#
# Retomada (se o processo cair):
#   python3 scripts/dados/extrair_gigaverbo_fase6_1b.py --meta 1000000000 \
#       --saida dados/embeddings/original/gigaverbo_fase6/gigaverbo_1b.txt \
#       --resume

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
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
DEFAULT_MAX_LEN_PALAVRA = 30  # palavra acima disso e considerada corrompida/lixo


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


def classificar_rejeicao(
    texto: str, min_palavras: int, max_palavras: int, max_len_palavra: int
) -> str | None:
    """Retorna o motivo da rejeicao ou None se o bloco for valido.

    Motivos:
      - padrao_lixo: lista numerada, URL, sem ponto final
      - tamanho:   n palavras fora de [min_palavras, max_palavras]
      - palavra_longa: palavra acima de max_len_palavra caracteres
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

    if any(len(p) >= max_len_palavra for p in palavras):
        return "palavra_longa"

    letras = [c for c in texto if c.isalpha()]
    if letras and sum(c.isupper() for c in letras) / len(letras) > 0.3:
        return "maiusculas"

    return None


def bloco_valido(
    texto: str, min_palavras: int, max_palavras: int, max_len_palavra: int
) -> bool:
    """Filtro de forma. Nao é filtro de qualidade nem de idioma."""
    return (
        classificar_rejeicao(texto, min_palavras, max_palavras, max_len_palavra)
        is None
    )


def espaco_livre_gb(caminho: Path) -> float:
    """Retorna espaco livre em GB na partição que contem `caminho`."""
    try:
        uso = shutil.disk_usage(str(caminho))
        return uso.free / (1024**3)
    except OSError:
        return float("inf")


def carregar_checkpoint(caminho: Path) -> dict | None:
    if caminho.is_file():
        try:
            return json.loads(caminho.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


def salvar_checkpoint(caminho: Path, estado: dict) -> None:
    tmp = caminho.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(estado, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(caminho)


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------
def main(
    meta_palavras: int,
    saida: Path | None = None,
    min_palavras: int = DEFAULT_MIN_PALAVRAS,
    max_palavras: int = DEFAULT_MAX_PALAVRAS,
    max_len_palavra: int = DEFAULT_MAX_LEN_PALAVRA,
    debug: bool = False,
    debug_path: Path | None = None,
    checkpoint_interval: int = 10_000,
    resume: bool = False,
    espaco_minimo_gb: float = 15.0,
):
    saida_txt = saida if saida else SAIDA_TXT_PADRAO
    saida_dir = saida_txt.parent
    saida_dir.mkdir(parents=True, exist_ok=True)

    saida_txt_temp = saida_dir / (saida_txt.stem + ".parcial.txt")
    saida_meta = saida_dir / (saida_txt.stem + ".meta.json")
    caminho_checkpoint = saida_dir / (saida_txt.stem + ".checkpoint.json")

    # Checagem de espaço em disco antes de iniciar
    livre_gb = espaco_livre_gb(saida_dir)
    if livre_gb < espaco_minimo_gb:
        print(
            f"AVISO: espaco livre em disco ({livre_gb:.1f} GB) abaixo do "
            f"minimo recomendado ({espaco_minimo_gb} GB) em {saida_dir}",
            file=sys.stderr,
        )
        resposta = input("Continuar mesmo assim? (s/N): ").strip().lower()
        if resposta != "s":
            print("Abortado pelo usuario.")
            sys.exit(1)

    rng = random.Random(SEED)

    ds = load_dataset(DATASET, split=SPLIT, streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=BUFFER)

    # Estado para retomada
    estado = {
        "total_palavras": 0,
        "blocos_aceitos": 0,
        "lidos": 0,
        "rejeicoes_por_motivo": {},
        "total_rejeitados": 0,
        "sha256": "",
        "meta_palavras": meta_palavras,
        "min_palavras": min_palavras,
        "max_palavras": max_palavras,
        "max_len_palavra": max_len_palavra,
        "seed": SEED,
        "gerado_em": None,
    }

    inicio_retomada = 0
    if resume:
        cp = carregar_checkpoint(caminho_checkpoint)
        if cp is not None:
            estado = cp
            inicio_retomada = estado["lidos"]
            print(
                f"Retomando checkpoint: lidos={estado['lidos']:,} "
                f"aceitos={estado['blocos_aceitos']:,} "
                f"palavras={estado['total_palavras']:,} / {meta_palavras:,}"
            )
            # Abre o parcial em modo append para continuar escrevendo
            modo = "a"
        else:
            print("Nenhum checkpoint encontrado. Começando do zero.")
            modo = "w"
    else:
        modo = "w"

    hash_sha = hashlib.sha256()
    if estado["sha256"]:
        # Reconstroi o hash a partir do estado salvo (nao e possível continuar
        # o hash incremental sem reler o arquivo; aqui marcamos para recalcular
        # no final se necessario). Para simplicidade, gravamos o hash acumulado
        # ate o checkpoint e atualizaremos apenas com o novo bloco.
        hash_sha = hashlib.sha256()
        # Nota: SHA-256 nao e concatenavel. Se precisar do hash exato do
        # arquivo inteiro apos retomada, recalcule no final sobre o arquivo.
        estado["sha256"] = ""

    debug_registros: list[dict] = [] if debug else None
    palavras_desde_ultimo_log = 0
    tempo_inicio = datetime.now()

    modo_abertura = modo
    with open(saida_txt_temp, modo_abertura, encoding="utf-8") as f:
        for exemplo in ds:
            estado["lidos"] += 1
            texto_bruto = (exemplo.get("text") or "").strip()
            if not texto_bruto:
                continue

            # Pula exemplos ja lidos na retomada (heurística simples)
            if resume and estado["lidos"] <= inicio_retomada:
                continue

            paragrafos = dividir_em_paragrafos(texto_bruto)
            for paragrafo in paragrafos:
                motivo = classificar_rejeicao(
                    paragrafo, min_palavras, max_palavras, max_len_palavra
                )
                if motivo is not None:
                    estado["rejeicoes_por_motivo"][motivo] = (
                        estado["rejeicoes_por_motivo"].get(motivo, 0) + 1
                    )
                    estado["total_rejeitados"] += 1
                    if debug and debug_registros is not None:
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
                estado["total_palavras"] += len(paragrafo.split())
                estado["blocos_aceitos"] += 1
                palavras_desde_ultimo_log += len(paragrafo.split())

                if estado["total_palavras"] >= meta_palavras:
                    break

                # Checkpoint e flush periodico
                if estado["blocos_aceitos"] % checkpoint_interval == 0:
                    f.flush()
                    os.fsync(f.fileno())
                    estado["sha256"] = hash_sha.hexdigest()
                    estado["gerado_em"] = datetime.now().isoformat(timespec="seconds")
                    salvar_checkpoint(caminho_checkpoint, estado)

                    agora = datetime.now()
                    delta = (agora - tempo_inicio).total_seconds()
                    taxa = (
                        estado["total_palavras"] / delta if delta > 0 else 0
                    )
                    aceitacao = (
                        estado["total_palavras"]
                        / max(
                            sum(
                                len(p.split())
                                for p in []
                            ),
                            1,
                        )
                    )
                    # taxa de aceitação aproximada (palavras aceitas / palavras lidas)
                    # como nao contamos palavras lidas de rejeitados individualmente,
                    # usamos exemplos lidos como proxies
                    print(
                        f"blocos={estado['blocos_aceitos']:,} "
                        f"palavras={estado['total_palavras']:,} / {meta_palavras:,} "
                        f"({estado['total_palavras']/meta_palavras*100:.1f}%) "
                        f"lidos={estado['lidos']:,} "
                        f"taxa_palavras_s={taxa:,.0f}"
                    )
                    tempo_inicio = agora

            if estado["total_palavras"] >= meta_palavras:
                break

    # Log de rejeicoes (apenas se debug)
    if debug and debug_registros is not None:
        dp = (
            debug_path
            if debug_path
            else saida_dir / (saida_txt.stem + ".rejeicoes.jsonl")
        )
        with open(dp, "w", encoding="utf-8") as f:
            for reg in debug_registros:
                f.write(json.dumps(reg, ensure_ascii=False) + "\n")
        print(f"\nLog de rejeicoes salvo em: {dp} ({len(debug_registros)} registros)")

    # Finaliza hash e checkpoint
    estado["sha256"] = hash_sha.hexdigest()
    estado["gerado_em"] = datetime.now().isoformat(timespec="seconds")
    salvar_checkpoint(caminho_checkpoint, estado)

    meta = {
        "dataset": DATASET,
        "split": SPLIT,
        "seed": SEED,
        "buffer_shuffle": BUFFER,
        "filtro": "bloco_valido v-fase7-1b (forma apenas, por paragrafo, com checkpoint)",
        "min_palavras": min_palavras,
        "max_palavras": max_palavras,
        "max_len_palavra": max_len_palavra,
        "meta_palavras": meta_palavras,
        "palavras_escritas": estado["total_palavras"],
        "blocos_aceitos": estado["blocos_aceitos"],
        "documentos_lidos": estado["lidos"],
        "rejeicoes_por_motivo": estado["rejeicoes_por_motivo"],
        "total_rejeitados": estado["total_rejeitados"],
        "sha256_conteudo": estado["sha256"],
        "gerado_em": estado["gerado_em"],
        "licenca": "pendente: licenca por subcorpus (monoHPLT, CrawlPT, m-C4) nao registrada",
    }
    saida_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Renomeia o arquivo temporario para o final só após o meta estar gravado
    saida_txt_temp.rename(saida_txt)

    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=int, default=1_000_000_000, help="Meta de palavras a extrair")
    ap.add_argument(
        "--saida", type=Path, default=None, help="Caminho do arquivo de saida"
    )
    ap.add_argument(
        "--min-palavras", type=int, default=DEFAULT_MIN_PALAVRAS, help="Minimo de palavras por paragrafo"
    )
    ap.add_argument(
        "--max-palavras", type=int, default=DEFAULT_MAX_PALAVRAS, help="Maximo de palavras por paragrafo"
    )
    ap.add_argument(
        "--max-len-palavra", type=int, default=DEFAULT_MAX_LEN_PALAVRA, help="Maximo de caracteres por palavra (anti-lixo)"
    )
    ap.add_argument(
        "--debug", action="store_true", default=False, help="Salva log detalhado de rejeicoes (desligado por padrão no 1B)"
    )
    ap.add_argument(
        "--debug-path", type=Path, default=None, help="Caminho do arquivo de log de rejeicoes"
    )
    ap.add_argument(
        "--checkpoint-interval", type=int, default=10_000, help="Intervalo de blocos para checkpoint/flush"
    )
    ap.add_argument(
        "--resume", action="store_true", default=False, help="Retorna de checkpoint existente"
    )
    ap.add_argument(
        "--espaco-minimo-gb", type=float, default=15.0, help="Espaco livre minimo em GB antes de iniciar"
    )
    args = ap.parse_args()
    main(
        args.meta,
        args.saida,
        args.min_palavras,
        args.max_palavras,
        args.max_len_palavra,
        args.debug,
        args.debug_path,
        args.checkpoint_interval,
        args.resume,
        args.espaco_minimo_gb,
    )
