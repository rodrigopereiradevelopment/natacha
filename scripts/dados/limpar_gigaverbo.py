#!/usr/bin/env python3
# scripts/dados/limpar_gigaverbo.py
# Pipeline de filtragem heurística (data curation) para o GigaVerbo.
# Aplica 4 filtros + dedup global e gera um corpus limpo pronto para treino.
#
# Uso:
#   python3 scripts/dados/limpar_gigaverbo.py \
#       --entrada dados/embeddings/original/gigaverbo_fase6/gigaverbo_amostra.txt \
#       --saida dados/embeddings/limpo/gigaverbo_50M_limpo.txt \
#       --meta-palavras 50000000

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO
# ---------------------------------------------------------------------------
DEFAULT_BLACKLIST = [
    # baixo calão / ofensivo
    "quenga", "puta", "caralho", "porra", "cacete", "merda", "vilão", "idiota",
    # apostas / cassino
    "bet", "cassino", "cassinos", "aposta", "apostas", "roleta", "bingo", "slot",
    # spam comercial / promoção
    "compre agora", "clique aqui", "clique no link", "promoção", "desconto",
    "frete grátis", "boleto", "cartão de crédito", "pix", "ganhe dinheiro",
    "trabalhe em casa", "renda extra", "milagre", "emagreça", "perca peso",
]


def carregar_blacklist(caminho: Path | None) -> list[str]:
    if caminho and caminho.is_file():
        with open(caminho, "r", encoding="utf-8") as f:
            return [linha.strip().lower() for linha in f if linha.strip()]
    return list(DEFAULT_BLACKLIST)


def ngramas_repetidos(texto: str, tamanho_ngrama: int = 5, max_repeticoes: int = 3) -> bool:
    """Retorna True se algum n-grama de `tamanho_ngrama` palavras se repetir
    mais de `max_repeticoes` vezes no mesmo bloco (spam de SEO)."""
    palavras = texto.split()
    if len(palavras) < tamanho_ngrama:
        return False
    contagem: dict[str, int] = {}
    for i in range(len(palavras) - tamanho_ngrama + 1):
        gram = " ".join(palavras[i : i + tamanho_ngrama]).lower()
        contagem[gram] = contagem.get(gram, 0) + 1
        if contagem[gram] > max_repeticoes:
            return True
    return False


def densidade_caracteres_estranhos(texto: str) -> float:
    """Fração de caracteres que não são letras, dígitos, espaços ou pontuação básica."""
    if not texto:
        return 0.0
    estranhos = sum(
        1
        for c in texto
        if not (c.isalnum() or c.isspace() or c in ".,!?;:()[]\"'…-–—¿¡")
    )
    return estranhos / len(texto)


def bloco_limpo(
    texto: str,
    min_palavras: int,
    max_palavras: int,
    blacklist: list[str],
    max_densidade_estranha: float,
    tamanho_ngrama: int,
    max_repeticoes: int,
) -> bool:
    palavras = texto.split()
    n = len(palavras)

    # Filtro 1: comprimento
    if n < min_palavras or n > max_palavras:
        return False, "comprimento"

    # Filtro 2: densidade de caracteres estranhos (HTML, URLs, emojis, $$$)
    if densidade_caracteres_estranhos(texto) > max_densidade_estranha:
        return False, "caracteres"

    # Filtro 3: blacklist (palavras-chave indesejadas)
    texto_lower = texto.lower()
    if any(palavra in texto_lower for palavra in blacklist):
        return False, "blacklist"

    # Filtro 4: repetição de n-gramas (spam de SEO)
    if ngramas_repetidos(texto, tamanho_ngrama, max_repeticoes):
        return False, "repeticao"

    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description="Limpa o GigaVerbo com filtros heurísticos.")
    ap.add_argument("--entrada", type=Path, required=True, help="Arquivo bruto (ex: gigaverbo_amostra.txt)")
    ap.add_argument("--saida", type=Path, required=True, help="Arquivo de saída limpo")
    ap.add_argument("--meta-palavras", type=int, default=50_000_000, help="Meta de palavras no arquivo limpo")
    ap.add_argument("--min-palavras", type=int, default=10, help="Mínimo de palavras por bloco")
    ap.add_argument("--max-palavras", type=int, default=200, help="Máximo de palavras por bloco")
    ap.add_argument("--max-densidade-estranha", type=float, default=0.10, help="Limite de caracteres não-alfabéticos (0-1)")
    ap.add_argument("--blacklist", type=Path, default=None, help="Arquivo com uma blacklist por linha")
    ap.add_argument("--tamanho-ngrama", type=int, default=6, help="Tamanho do n-grama para detecção de repetição")
    ap.add_argument("--max-repeticoes", type=int, default=5, help="Máx. repetições de um mesmo n-grama")
    ap.add_argument("--dedup", action="store_true", default=True, help="Remove linhas duplicadas (ativado por padrão)")
    args = ap.parse_args()

    if not args.entrada.is_file():
        print(f"Erro: arquivo de entrada não encontrado: {args.entrada}", file=sys.stderr)
        sys.exit(1)

    blacklist = carregar_blacklist(args.blacklist)
    print(f"Blacklist: {len(blacklist)} termos")
    print(f"Filtros: {args.min_palavras}-{args.max_palavras} palavras | densidade estranha <= {args.max_densidade_estranha} | "
          f"ngrama={args.tamanho_ngrama} max_rep={args.max_repeticoes} | dedup={'sim' if args.dedup else 'nao'}")
    print(f"Meta: {args.meta_palavras:,} palavras limpas\n")

    args.saida.parent.mkdir(parents=True, exist_ok=True)

    contadores: dict[str, int] = {"ok": 0, "comprimento": 0, "caracteres": 0, "blacklist": 0, "repeticao": 0}
    palavras_acumuladas = 0
    hashes_vistos: set[str] = set()
    blocos_lidos = 0

    with open(args.entrada, "r", encoding="utf-8") as f_in, \
         open(args.saida, "w", encoding="utf-8") as f_out:

        for linha in f_in:
            texto = linha.strip()
            if not texto:
                continue
            blocos_lidos += 1

            # Dedup global por hash do conteúdo normalizado
            if args.dedup:
                h = hashlib.sha256(texto.encode("utf-8")).hexdigest()
                if h in hashes_vistos:
                    contadores["repeticao"] += 1  # conta como duplicata (repetição)
                    continue
                hashes_vistos.add(h)

            valido, motivo = bloco_limpo(
                texto,
                args.min_palavras,
                args.max_palavras,
                blacklist,
                args.max_densidade_estranha,
                args.tamanho_ngrama,
                args.max_repeticoes,
            )

            if not valido:
                contadores[motivo] += 1
                continue

            f_out.write(texto + "\n")
            palavras_acumuladas += len(texto.split())
            contadores["ok"] += 1

            if palavras_acumuladas >= args.meta_palavras:
                break

            if contadores["ok"] % 50_000 == 0:
                print(f"  aceitos={contadores['ok']:,} palavras={palavras_acumuladas:,} lidos={blocos_lidos:,}")

    # Estatísticas finais
    total_descartados = sum(v for k, v in contadores.items() if k != "ok")
    estat = {
        "entrada": str(args.entrada),
        "saida": str(args.saida),
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "blocos_lidos": blocos_lidos,
        "blocos_aceitos": contadores["ok"],
        "blocos_descartados": total_descartados,
        "descartes_por_motivo": {k: v for k, v in contadores.items() if k != "ok"},
        "palavras_limpas": palavras_acumuladas,
        "meta_palavras": args.meta_palavras,
        "meta_atingida": palavras_acumuladas >= args.meta_palavras,
        "taxa_aproveitamento": contadores["ok"] / max(blocos_lidos, 1),
    }
    meta_path = args.saida.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(estat, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print("LIMPEZA CONCLUÍDA")
    print("=" * 60)
    print(f"Blocos lidos:        {blocos_lidos:,}")
    print(f"Blocos aceitos:      {contadores['ok']:,}")
    print(f"Blocos descartados:  {total_descartados:,}")
    for motivo, qtd in contadores.items():
        if motivo != "ok":
            print(f"  - {motivo}: {qtd:,}")
    print(f"Palavras limpas:     {palavras_acumuladas:,} (meta {args.meta_palavras:,})")
    print(f"Meta atingida:       {'SIM' if estat['meta_atingida'] else 'NAO'}")
    print(f"Taxa aproveitamento: {estat['taxa_aproveitamento']*100:.1f}%")
    print(f"Arquivo salvo:       {args.saida}")
    print(f"Meta salvo em:       {meta_path}")


if __name__ == "__main__":
    main()
