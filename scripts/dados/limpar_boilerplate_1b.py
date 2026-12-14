#!/usr/bin/env python3
# scripts/dados/limpar_boilerplate_1b.py
"""Trimmer conservador de boilerplate de web para corpora de 1 linha por parágrafo.

Diferente de ``scripts/dados/limpar_gigaverbo.py`` (que descarta linhas inteiras
por comprimento/blacklist), este script remove apenas trechos de interface —
menus, CTAs, rodapés, arquivos de meses, templates de streaming — e preserva a
prosa restante.  A linha só é descartada quando o que sobra é insuficiente
(menos de 8 palavras) ou quando ela é claramente um template repetitivo.

Regras deliberadamente contextuais: nenhuma palavra comum do português derruba
uma frase sozinha.  Só removemos sequências típicas de interface, chamadas de
ação isoladas e templates.

Uso (preview em recorte, não grava arquivo):
  python3 scripts/dados/limpar_boilerplate_1b.py --preview --amostra 100000
  python3 scripts/dados/limpar_boilerplate_1b.py --preview --pular 4000000 --amostra 100000

Uso (arquivo completo):
  python3 scripts/dados/limpar_boilerplate_1b.py \
      --entrada dados/embeddings/limpo/gigaverbo_1b_limpo_final.txt \
      --saida   dados/embeddings/limpo/gigaverbo_1b_limpo_v2.txt \
      --meta    dados/embeddings/limpo/gigaverbo_1b_limpo_v2.meta.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO
# ---------------------------------------------------------------------------
VERSAO = "2.1"                   # trimmer conservador + dump social/UI
MIN_PALAVRAS_RESTANTES = 8      # abaixo disso a linha vira lixo e é descartada
LIMITE_CURTA = 60               # só processamos linhas com > 60 palavras
MAX_EXEMPLOS = 6                # exemplos por categoria no preview

MESES = (
    r"(?:janeiro|fevereiro|mar[cç]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro"
    r"|january|february|march|april|may|june|july|august|september|october|november|december)"
)
MES_ANO = rf"{MESES}\s*(?:de\s+|/\s*)?(?:19|20)\d{{2}}"

# --- navegação / estrutura de site -----------------------------------------
RE_SKIP = re.compile(
    r"\b(?:skip to (?:main )?content|pular para o conte[uú]do|ir para o conte[uú]do|"
    r"voltar ao (?:topo|conte[uú]do)|back to top)\b[^\w]{0,3}",
    re.IGNORECASE,
)
RE_MES_SEQ = re.compile(
    rf"\b(?:{MES_ANO})(?:[\s,;|•»/–—-]+(?:{MES_ANO})){{2,}}\b",
    re.IGNORECASE,
)
# "Posts sobre X escritos por Y" é cabeçalho de arquivo WordPress.  Limitamos o
# autor a poucos tokens para não engolir a prosa que vem logo depois.
RE_POSTS_ABOUT = re.compile(
    r"\bposts? (?:about|sobre) [^.!?|•»]{1,140}? (?:written by|escrit[oa]s? por)"
    r"(?:\s+[^\s.!?|•»]+){1,3}",
    re.IGNORECASE,
)
RE_TUMBLR = re.compile(
    r"\b(?:find and follow|follow) posts tagged [^.!?]{1,140}? on tumblr\b",
    re.IGNORECASE,
)

# --- chamadas de ação -------------------------------------------------------
CTA = (
    r"(?:leia mais|saiba mais|ler mais|continue lendo|continuar a ler|read more|"
    r"learn more|ver mais|veja mais|clique aqui|click here|acesse agora|confira)"
)
RE_CTA_TRUNC = re.compile(rf"\b{CTA}\s*(?:\.{{2,}}|…|→|»|>>|>)", re.IGNORECASE)
RE_CTA_SOZINHO = re.compile(
    rf"(?:(?<=[.!?…»|•;:])\s*|\A){CTA}(?=\s*(?:[.!?…»|•;:]|\Z))",
    re.IGNORECASE,
)

# --- comentários ------------------------------------------------------------
RE_COMENTARIO = re.compile(
    r"(?:(?<=[.!?…»|•;:])\s*|\A)(?:deixe|deixar|deixa)\s+(?:um\s+|seu\s+)?coment[aá]rio\b[^\w]{0,3}"
    r"|\bleave a (?:reply|comment)\b[^\w]{0,3}"
    r"|\bseja o primeiro a comentar\b[^\w]{0,3}"
    r"|\bcoment[aá]rios? (?:est[aã]o )?fechados\b[^\w]{0,3}",
    re.IGNORECASE,
)

# --- newsletter / redes / promoção (frases inteiras curtas) -----------------
RE_CTA_FRASE = re.compile(
    r"\b(?:assine|assinar|inscreva-se|inscrever-se|subscreva|subscrever|cadastre-se|registre-se)\b"
    r"[^.!?]{0,90}\b(?:newsletter|boletim|mailing|novidades)\b"
    r"|\b(?:siga-me|siga-nos|siga nosso|curta nossa|follow us|share this)\b"
    r"|\breceba (?:nossas|nossos) (?:novidades|ofertas)\b"
    r"|\bfique por dentro de (?:tudo|todas)\b",
    re.IGNORECASE,
)

# --- compartilhamento social / assinatura de feed ---------------------------
# Plataformas podem vir grudadas em CamelCase (ex.: "TwitterCompartilhar"),
# por isso usamos (?![a-z]) em vez de \b no fim.
RE_SOCIAL_RUN = re.compile(
    r"(?:compartilhar|compartilhe|share)\s+(?:(?:no|na|em|on|via|com o|com a)\s+)?"
    r"(?:twitter|facebook|whatsapp|linkedin|pinterest|telegram|tumblr|e-?mail)(?!(?-i:[a-zà-ÿ]))"
    r"|\b(?:enviar|send)\s+(?:por|via|by)\s+e-?mail(?!(?-i:[a-zà-ÿ]))"
    r"|blogthis!?"
    r"|\bassinar:\s*(?:postagens|posts|coment[aá]rios)(?:\s*\(atom\))?"
    r"|\b(?:posts?|comments?)\s*\(atom\)",
    re.IGNORECASE,
)

# --- dump de redes sociais / widgets de login ------------------------------
_PLAT = (
    r"(?:Facebook|Twitter|Instagram|YouTube|Youtube|Google\+|LinkedIn|Pinterest|"
    r"TikTok|Telegram|WhatsApp|Insta)"
)
RE_PLATAFORMA = re.compile(_PLAT, re.IGNORECASE)
RE_PLATAFORMA_RUN = re.compile(
    rf"{_PLAT}(?:\s*{_PLAT})+(?!(?-i:[a-zà-ÿ]))", re.IGNORECASE
)
RE_SOCIAL_CTA = re.compile(
    rf"(?:veja|visite|siga|curta|acompanhe|assine)\s+(?:nosso|nossa|o|a|nos|no)\s+"
    rf"(?:twitter|facebook|instagram|youtube|canal|insta|google\+|linkedin|pinterest|"
    rf"tiktok|telegram|whatsapp)(?!(?-i:[a-zà-ÿ]))",
    re.IGNORECASE,
)
RE_UI_CTA = re.compile(
    r"\b(?:Siga-nos|Siga-me|Curta nossa|Assine|Subscribe|Join Us|Sign in|Login|"
    r"Remember me|Esqueceu a senha|Mais lidas|Boletim de Notícias|Desenvolvida por|"
    r"Fique ligado|Se inscrever)\b",
    re.IGNORECASE,
)

# --- rodapé Blogger/WordPress antigo ---------------------------------------
RE_FOOTER_CTX = re.compile(
    r"\b(?:Postado por|Postagens \(Atom\)|Postar coment[aá]rios|Assinar:|"
    r"Compartilhar no|Enviar por e-mail|Nenhum coment[aá]rio|Coment[aá]rios:|"
    r"Postagem mais (?:recente|antiga)|Adicionar coment[aá]rio|Carregar mais|"
    r"ResponderExcluir|Postagens populares)\b",
    re.IGNORECASE,
)
RE_BLOGSPOT = re.compile(
    r"\bPostado por [^.!?]{0,70}?(?:às|as)\s+\d{1,2}:\d{2}(?::\d{2})?"
    r"|\bNenhum coment[aá]rio:?"
    r"|\b\d+ coment[aá]rios:?"
    r"|\bPostage(?:m|ns) mais (?:recente|recentes|antiga|antigas)\b"
    r"|\bP[áa]gina inicial\b"
    r"|\bRea[cç][oõ]es:"
    r"|\bP[áa]gina:\s*Informa[cç][oõ]es\b"
    r"|\bAdicionar coment[aá]rio\b"
    r"|\bCarregar mais(?:\.{2,}|…)?"
    r"|\bResponderExcluir\b"
    r"|\bPostagens populares\b"
    r"|\bAssinar:?\s*Postar coment[aá]rios(?:\s*\(Atom\))?",
    re.IGNORECASE,
)

# --- paginação de listas de posts ------------------------------------------
RE_PAGINACAO = re.compile(
    r"\b(?:prev|next|anterior|seguinte|page \d+ of \d+|p[aá]gina \d+ de \d+)\b[^\w]{0,3}",
    re.IGNORECASE,
)
RE_PAGINACAO_CTX = re.compile(
    r"(?:\bp[aá]gina \d+ de \d+\b|\bpage \d+ of \d+\b|«\s*first|\blast\s*»)",
    re.IGNORECASE,
)

# --- breadcrumb (A / B / C) e metadados de post -----------------------------
_TOKEN_CRUMB = r"[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ-]{0,20}(?:\s+[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ-]{0,20})?"
RE_CRUMB = re.compile(
    rf"\b(?:{_TOKEN_CRUMB})(?:\s*/\s*(?:{_TOKEN_CRUMB})){{3,}}\b"
)
RE_POST_META = re.compile(
    r"\b(?:Published|Publicado|Postado)\s+(?:em\s+)?"
    r"(?:\d{1,2}/\d{1,2}/\d{4}|\d{1,2}\s+de\s+\w+\s+de\s+\d{4})"
    r"(?:\s+por\s+[^.!?]{1,50}?)?(?=\s*(?:[.·|•»]|$))",
    re.IGNORECASE,
)
RE_POST_META2 = re.compile(
    r"\bLast modified\s+\d{1,2}/\d{1,2}/\d{4}"
    r"|\b\d{1,2}/\d{1,2}/\d{4}\s+por\s+[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ]+"
    r"(?:\s+[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ]+){0,3}(?=\s*·)"
    r"|\bPublished\s+\d{1,2}/\d{1,2}/\d{4}(?:\s*·)?",
    re.IGNORECASE,
)

# --- rodapé / copyright -----------------------------------------------------
RE_RODAPE = re.compile(
    r"\b(?:todos os direitos reservados|all rights reserved|powered by wordpress|"
    r"designed by [^.!?]{0,40}|voltar ao topo|back to top)\b[^.!?]{0,20}"
    r"|(?:©|\(c\)|copyright)\s*(?:19|20)\d{2}[^.!?]{0,100}",
    re.IGNORECASE,
)

# --- URLs soltas ------------------------------------------------------------
RE_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
RE_DOMINIO = re.compile(
    r"\b[\w-]+(?:\.[\w-]+)+\.(?:com|com\.br|net|org|br|io|info|blog)(?:/\S*)?",
    re.IGNORECASE,
)

# --- template de catálogo/pirataria/streaming -------------------------------
STREAM_HINTS = [
    r"como [eé] t[ií]pico,? este filme foi filmado",
    r"voc[eê] pode assistir (?:a )?este filme completo",
    r"filme completo dublado",
    r"dublado e gratuito",
    r"v[ií]deo on demand|pay per view",
    r"blu-?ray com som dolby",
    r"o trailer oficial pode ser visto",
    r"assistir online|s[eé]ries? completas?",
    r"torrent|magnet link",
    r"download gr[aá]tis",
]
RE_STREAM = re.compile("|".join(f"(?:{p})" for p in STREAM_HINTS), re.IGNORECASE)

# --- tag cloud / lista de categorias ---------------------------------------
RE_TAGCLOUD = re.compile(
    r"\b(?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ-]{1,14})(?:\s+(?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ-]{1,14})){11,}\b"
)
NAV_CONTEXT = re.compile(
    r"\b(?:skip to content|pular para o conte[uú]do|posts? (?:about|sobre)|"
    r"arquivos?|categorias?|tags?)\b",
    re.IGNORECASE,
)
# Marcador forte de dump de página: permite remover runs de links de navegação.
RE_SITE_NAV = re.compile(
    r"\b(?:skip to (?:main )?content|pular para o conte[uú]do|alternar navega[cç][aã]o|"
    r"toggle navigation|menu principal|menu de navega[cç][aã]o)\b",
    re.IGNORECASE,
)
RE_NAV_RUN = re.compile(
    r"\b(?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ&.'’-]{0,16})"
    r"(?:\s+(?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ&.'’-]{0,16})){4,}\b"
)
# Contexto explícito de dump de navegação (mais seguro que "menu" solto).
RE_NAV_DUMP_CTX = re.compile(
    r"(?<!\w)(?:top menu|menu principal|menu de navega[cç][aã]o|alternar navega[cç][aã]o|"
    r"search for:|tag:|arquivos:|categorias\s+(?-i:[A-ZÁÉÍÓÚÂÊÔÃÕÇ])|"
    r"home\s+(?-i:[A-ZÁÉÍÓÚÂÊÔÃÕÇ]))",
    re.IGNORECASE,
)
# Runs de 4+ palavras capitalizadas (aceita & e hífen) em contexto de nav.
RE_NAV_TOKEN_RUN = re.compile(
    r"\b(?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ&.'’-]{0,16})"
    r"(?:\s+(?:&\s+)?(?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ&.'’-]{0,16})){3,}\b"
)
# Vocabulário típico de menu, usado só para medir densidade de dump.
RE_NAV_LABEL = re.compile(
    r"\b(?:home|in[ií]cio|not[ií]cias|entrevistas|cr[ií]ticas|listas|em cartaz|tv|"
    r"v[ií]deos|n[uú]meros|agenda|apoie|dicas|sobre|contato|contact|buscar|pesquisar|"
    r"search for|menu|top menu|categorias?|tags?|arquivos?|news|postagens populares|"
    r"conecte-se)\b",
    re.IGNORECASE,
)
# Rótulos de interface que podem ser removidos isoladamente.
RE_LABEL = re.compile(r"\b(?:search for:|tag:|categorias:|arquivos:)\s*", re.IGNORECASE)
# Cabeçalho de comentário anônimo do Blogger: "Anônimo4 de janeiro de 2015 22:16".
RE_COMMENT_META = re.compile(
    r"\bAn[ôo]nimo\d*\s+de\s+\w+\s+de\s+\d{4}\s+\d{1,2}:\d{2}\b",
    re.IGNORECASE,
)

RE_ESPACOS = re.compile(r"[ \t\u00a0]+")
RE_ESPACO_PONTUACAO = re.compile(r"\s+([,.;:!?])")
RE_BORDAS = " \t.,;:|–—-/•»…·"
RE_SEPARADOR_ORFAO = re.compile(r"(?:\s*[|•»·]\s*){2,}")


# ---------------------------------------------------------------------------
# TRIM
# ---------------------------------------------------------------------------
def _limpar_sobras(texto: str) -> str:
    texto = RE_ESPACOS.sub(" ", texto)
    texto = RE_ESPACO_PONTUACAO.sub(r"\1", texto)
    texto = RE_SEPARADOR_ORFAO.sub(" ", texto)
    texto = RE_ESPACOS.sub(" ", texto)
    return texto.strip(RE_BORDAS)


def _remover_frases_boiler(texto: str, contadores: Counter) -> tuple[str, bool]:
    """Remove frases curtas que são só CTA (newsletter/redes)."""
    partes = re.split(r"(?<=[.!?…])\s+", texto)
    if len(partes) == 1:
        return texto, False
    mantidas = []
    removeu = False
    for parte in partes:
        if RE_CTA_FRASE.search(parte) and len(parte.split()) <= 30:
            contadores["cta_frase"] += 1
            removeu = True
            continue
        mantidas.append(parte)
    return (" ".join(mantidas), True) if removeu else (texto, False)


def aparar_linha(linha: str, contadores: Counter) -> tuple[str, bool]:
    """Apara boilerplate da linha. Retorna (nova_linha, descartar)."""
    t = linha.strip()
    palavras_antes = len(t.split())
    if palavras_antes <= LIMITE_CURTA:
        return linha.rstrip("\n"), False

    nav_antes = bool(NAV_CONTEXT.search(t))
    nav_forte = bool(RE_SITE_NAV.search(t))
    nav_dump = bool(RE_NAV_DUMP_CTX.search(t)) or nav_forte
    footer_ctx = bool(RE_FOOTER_CTX.search(t))
    nav_labels = len(RE_NAV_LABEL.findall(t))
    plataformas = len({m.group(0).lower() for m in RE_PLATAFORMA.finditer(t)})
    ui_ctas = len(RE_UI_CTA.findall(t))

    # Dump de widgets de redes/login: muitos ícones + vários CTAs de interface.
    if plataformas >= 4 and ui_ctas >= 3:
        contadores["ui_dump"] += 1
        return "", True

    removeu = False
    if plataformas >= 3:
        novo, n = RE_PLATAFORMA_RUN.subn(" ", t)
        if n:
            contadores["plataforma_run"] += n
            t = novo
            removeu = True

    t, removeu_frases = _remover_frases_boiler(t, contadores)
    removeu = removeu or removeu_frases

    for nome, rx in (
        ("meses", RE_MES_SEQ),
        ("site_nav", RE_SITE_NAV),
        ("skip_nav", RE_SKIP),
        ("posts_about", RE_POSTS_ABOUT),
        ("tumblr", RE_TUMBLR),
        ("cta_truncado", RE_CTA_TRUNC),
        ("cta_sozinho", RE_CTA_SOZINHO),
        ("comentario", RE_COMENTARIO),
        ("comment_meta", RE_COMMENT_META),
        ("social", RE_SOCIAL_RUN),
        ("social_cta", RE_SOCIAL_CTA),
        ("label", RE_LABEL),
        ("crumb", RE_CRUMB),
        ("post_meta", RE_POST_META),
        ("post_meta", RE_POST_META2),
        ("rodape", RE_RODAPE),
        ("url", RE_URL),
        ("dominio", RE_DOMINIO),
    ):
        novo, n = rx.subn(" ", t)
        if n:
            contadores[nome] += n
            t = novo
            removeu = True

    if nav_antes:
        novo, n = RE_TAGCLOUD.subn(" ", t)
        if n:
            contadores["tagcloud"] += n
            t = novo
            removeu = True

    if nav_forte:
        novo, n = RE_NAV_RUN.subn(" ", t)
        if n:
            contadores["nav_run"] += n
            t = novo
            removeu = True

    if nav_forte or RE_PAGINACAO_CTX.search(t):
        novo, n = RE_PAGINACAO.subn(" ", t)
        if n:
            contadores["paginacao"] += n
            t = novo
            removeu = True

    if nav_dump:
        novo, n = RE_NAV_TOKEN_RUN.subn(" ", t)
        if n:
            contadores["nav_token_run"] += n
            t = novo
            removeu = True

    if footer_ctx:
        novo, n = RE_BLOGSPOT.subn(" ", t)
        if n:
            contadores["blogspot"] += n
            t = novo
            removeu = True

    if not removeu:
        # Nada de boilerplate: preserva a linha byte a byte.
        return linha.rstrip("\n"), False

    t = _limpar_sobras(t)

    # Dump de menu: muitos rótulos de navegação em poucas palavras.
    if palavras_antes and nav_labels >= 8 and nav_labels / palavras_antes >= 0.12:
        contadores["nav_dump"] += 1
        return "", True

    # Template de streaming/pirataria: linha inteira é catálogo repetitivo.
    if len(RE_STREAM.findall(t)) >= 3:
        contadores["stream_template"] += 1
        return "", True

    palavras_depois = len(t.split())
    if palavras_depois < MIN_PALAVRAS_RESTANTES:
        contadores["linha_lixo"] += 1
        return "", True

    contadores["aparada"] += 1
    return t, False


# ---------------------------------------------------------------------------
# PREVIEW
# ---------------------------------------------------------------------------
def _resumo(txt: str, limite: int = 240) -> str:
    txt = " ".join(txt.split())
    return txt if len(txt) <= limite else txt[:limite] + "…"


def imprimir_exemplos(exemplos: dict[str, list[tuple[str, str]]]) -> None:
    titulos = {
        "aparada": "LINHAS APARADAS (boilerplate removido, prosa preservada)",
        "descartada": "LINHAS DESCARTADAS (restou pouco ou template)",
        "preservada": "LINHAS LONGAS PRESERVADAS (sem boilerplate)",
    }
    for chave, titulo in titulos.items():
        itens = exemplos.get(chave, [])
        print(f"\n{'=' * 78}\n{titulo} — {len(itens)} exemplo(s)\n{'=' * 78}")
        for antes, depois in itens:
            print(f"  ANTES : {_resumo(antes)}")
            if chave == "aparada":
                print(f"  DEPOIS: {_resumo(depois)}")
            print()


# ---------------------------------------------------------------------------
# AUDITORIA
# ---------------------------------------------------------------------------
AUDIT_RX = [
    ("meses", RE_MES_SEQ),
    ("skip_nav", RE_SKIP),
    ("posts_about", RE_POSTS_ABOUT),
    ("tumblr", RE_TUMBLR),
    ("cta_truncado", RE_CTA_TRUNC),
    ("cta_sozinho", RE_CTA_SOZINHO),
    ("comentario", RE_COMENTARIO),
    ("comment_meta", RE_COMMENT_META),
    ("cta_frase", RE_CTA_FRASE),
    ("social", RE_SOCIAL_RUN),
    ("social_cta", RE_SOCIAL_CTA),
    ("label", RE_LABEL),
    ("crumb", RE_CRUMB),
    ("post_meta", RE_POST_META),
    ("post_meta", RE_POST_META2),
    ("rodape", RE_RODAPE),
]


def _flags_auditoria(texto: str) -> list[str]:
    flags = [nome for nome, rx in AUDIT_RX if rx.search(texto)]
    if len(RE_STREAM.findall(texto)) >= 2:
        flags.append("stream_template")
    if RE_SITE_NAV.search(texto) and RE_NAV_RUN.search(texto):
        flags.append("nav_run")
    if RE_FOOTER_CTX.search(texto) and RE_BLOGSPOT.search(texto):
        flags.append("blogspot")
    palavras = len(texto.split())
    labels = len(RE_NAV_LABEL.findall(texto))
    if RE_NAV_DUMP_CTX.search(texto) or (palavras and labels >= 8 and labels / palavras >= 0.12):
        flags.append("nav_dump")
    plataformas = len({m.group(0).lower() for m in RE_PLATAFORMA.finditer(texto)})
    if plataformas >= 4 and len(RE_UI_CTA.findall(texto)) >= 3:
        flags.append("ui_dump")
    return flags


def auditar_saida(saida: Path, meta_path: Path, n: int, seed: int) -> int:
    """Amostra n linhas longas (reservoir, seed fixa) e mede boilerplate residual."""
    import random

    rng = random.Random(seed)
    reservatorio: list[str] = []
    vistos = 0
    total_linhas = 0
    total_palavras = 0
    longas = 0

    with open(saida, "r", encoding="utf-8", errors="replace") as f:
        for linha in f:
            total_linhas += 1
            t = linha.strip()
            if not t:
                continue
            palavras = len(t.split())
            total_palavras += palavras
            if palavras <= LIMITE_CURTA:
                continue
            longas += 1
            vistos += 1
            if len(reservatorio) < n:
                reservatorio.append(t)
            else:
                j = rng.randrange(vistos)
                if j < n:
                    reservatorio[j] = t

    print("=" * 78)
    print(f"AUDITORIA — {saida}")
    print("=" * 78)
    print(f"  linhas no arquivo        : {total_linhas:,}")
    print(f"  palavras no arquivo      : {total_palavras:,}")
    print(f"  linhas longas (>60)      : {longas:,}")
    print(f"  amostra                  : {len(reservatorio)} linhas (seed={seed})")

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            print(f"  metadados                : {meta_path}")
            print(f"    linhas_descartadas     : {meta.get('linhas_descartadas'):,}")
            print(f"    retenção de palavras   : {meta.get('retencao_palavras_pct')}%")
        except (OSError, json.JSONDecodeError):
            pass

    sinalizadas = 0
    for i, t in enumerate(reservatorio, 1):
        flags = _flags_auditoria(t)
        if flags:
            sinalizadas += 1
        marca = "BOILERPLATE" if flags else "ok"
        print(f"\n  [{i:02d}] {marca}" + (f" ({', '.join(flags)})" if flags else ""))
        print(f"       {_resumo(t, 320)}")

    taxa = sinalizadas / len(reservatorio) * 100 if reservatorio else 0.0
    print("\n" + "=" * 78)
    print(f"  linhas com boilerplate residual: {sinalizadas}/{len(reservatorio)} = {taxa:.1f}%")
    print(f"  meta: <5%  ->  {'OK' if taxa < 5 else 'ACIMA DO ALVO'}")
    print("=" * 78)
    return 0


# ---------------------------------------------------------------------------
# RETOMADA
# ---------------------------------------------------------------------------
def preparar_retomada(caminho: Path) -> tuple[int, int]:
    """Corta uma linha final incompleta e devolve (linhas_completas, palavras).

    Cada linha de entrada produz exatamente uma linha de saída (linhas em branco
    e linhas descartadas viram "\\n"), então o número de linhas já gravadas é o
    número de linhas de entrada já processadas.
    """
    with open(caminho, "rb+") as f:
        f.seek(0, 2)
        tamanho = f.tell()
        pos = tamanho
        ultimo_nl = -1
        while pos > 0:
            inicio = max(0, pos - 65536)
            f.seek(inicio)
            bloco = f.read(pos - inicio)
            idx = bloco.rfind(b"\n")
            if idx != -1:
                ultimo_nl = inicio + idx
                break
            pos = inicio
        if ultimo_nl == -1:
            f.truncate(0)
        elif ultimo_nl + 1 != tamanho:
            f.truncate(ultimo_nl + 1)

    linhas = 0
    palavras = 0
    with open(caminho, "r", encoding="utf-8", errors="replace") as f:
        for linha in f:
            linhas += 1
            t = linha.strip()
            if t:
                palavras += len(t.split())
    return linhas, palavras


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Trimmer conservador de boilerplate de web.")
    ap.add_argument("--entrada", type=Path,
                    default=Path("dados/embeddings/limpo/gigaverbo_1b_limpo_final.txt"))
    ap.add_argument("--saida", type=Path,
                    default=Path("dados/embeddings/limpo/gigaverbo_1b_limpo_v2.txt"))
    ap.add_argument("--meta", type=Path,
                    default=Path("dados/embeddings/limpo/gigaverbo_1b_limpo_v2.meta.json"))
    ap.add_argument("--preview", action="store_true", help="Não grava arquivo; só mostra exemplos.")
    ap.add_argument("--amostra", type=int, default=0,
                    help="Processa apenas N linhas (0 = arquivo inteiro).")
    ap.add_argument("--pular", type=int, default=0,
                    help="Pula as primeiras N linhas antes de começar.")
    ap.add_argument("--retomar", action="store_true",
                    help="Continua um --saida parcial, pulando as linhas já gravadas.")
    ap.add_argument("--exemplos", type=int, default=MAX_EXEMPLOS,
                    help="Exemplos por categoria no preview.")
    ap.add_argument("--auditar", action="store_true",
                    help="Audita --saida (amostra aleatória de linhas longas) e sai.")
    ap.add_argument("--auditar-n", type=int, default=30,
                    help="Tamanho da amostra de auditoria (default: 30).")
    ap.add_argument("--seed", type=int, default=42,
                    help="Semente da amostra de auditoria (default: 42).")
    args = ap.parse_args()

    if args.auditar:
        if not args.saida.exists():
            print(f"ERRO: saída não encontrada para auditar: {args.saida}", file=sys.stderr)
            return 1
        return auditar_saida(args.saida, args.meta, args.auditar_n, args.seed)

    if not args.entrada.exists():
        print(f"ERRO: entrada não encontrada: {args.entrada}", file=sys.stderr)
        return 1
    if not args.preview and args.saida.resolve() == args.entrada.resolve():
        print("ERRO: --saida não pode ser igual a --entrada", file=sys.stderr)
        return 1

    exemplos: dict[str, list[tuple[str, str]]] = {"aparada": [], "descartada": [], "preservada": []}
    contadores = Counter()
    linhas_lidas = 0
    linhas_em_branco = 0
    linhas_curtas = 0
    linhas_longas = 0
    linhas_mantidas = 0
    palavras_antes = 0
    palavras_depois = 0
    bytes_entrada = 0
    bytes_saida = 0
    inicio = time.time()

    linhas_ja = 0
    palavras_ja = 0
    retomado = False
    saida = None
    if not args.preview:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        if args.retomar:
            if not args.saida.exists():
                print(f"ERRO: --retomar exige uma saída parcial existente: {args.saida}", file=sys.stderr)
                return 1
            linhas_ja, palavras_ja = preparar_retomada(args.saida)
            args.pular = linhas_ja
            retomado = True
            print(f"Retomando: {linhas_ja:,} linhas já no arquivo; "
                  f"pulando as mesmas linhas da entrada.", file=sys.stderr)
            saida = open(args.saida, "a", encoding="utf-8", errors="replace", newline="\n")
        else:
            if args.saida.exists():
                print(f"ERRO: saída já existe, não sobrescrevo: {args.saida}", file=sys.stderr)
                return 1
            saida = open(args.saida, "w", encoding="utf-8", errors="replace", newline="\n")

    try:
        with open(args.entrada, "rb") as f:
            for indice, linha_bytes in enumerate(f):
                if indice < args.pular:
                    continue
                if args.amostra and linhas_lidas >= args.amostra:
                    break
                linhas_lidas += 1
                bytes_entrada += len(linha_bytes)

                linha = linha_bytes.decode("utf-8", errors="replace")
                if not linha.strip():
                    linhas_em_branco += 1
                    if saida:
                        saida.write("\n")
                        bytes_saida += 1
                    continue

                # Filtro barato: menos de 60 espaços => no máximo ~61 palavras.
                if linha.count(" ") < LIMITE_CURTA:
                    linhas_curtas += 1
                    if saida:
                        saida.write(linha)
                        bytes_saida += len(linha.encode("utf-8"))
                    continue

                linhas_longas += 1
                antes = len(linha.split())
                palavras_antes += antes
                nova, descartar = aparar_linha(linha, contadores)
                depois = 0 if descartar else len(nova.split())
                palavras_depois += depois

                if descartar:
                    if len(exemplos["descartada"]) < args.exemplos:
                        exemplos["descartada"].append((linha.strip(), ""))
                    if saida:
                        # Mantém a separação de parágrafos sem a linha.
                        saida.write("\n")
                        bytes_saida += 1
                    continue

                linhas_mantidas += 1
                if depois == antes:
                    if len(exemplos["preservada"]) < args.exemplos and antes > 80:
                        exemplos["preservada"].append((nova, nova))
                elif len(exemplos["aparada"]) < args.exemplos:
                    exemplos["aparada"].append((linha.strip(), nova))

                if saida:
                    saida.write(nova + "\n")
                    bytes_saida += len(nova.encode("utf-8")) + 1

                if args.preview and linhas_lidas % 500000 == 0:
                    print(f"  ... {linhas_lidas:,} linhas lidas", file=sys.stderr)
    finally:
        if saida:
            saida.close()

    duracao = time.time() - inicio
    print("\n" + "=" * 78)
    print("RESUMO DA LIMPEZA")
    print("=" * 78)
    print(f"  entrada                : {args.entrada}")
    if not args.preview:
        print(f"  saída                  : {args.saida}")
    print(f"  linhas lidas           : {linhas_lidas:,}")
    print(f"  linhas em branco       : {linhas_em_branco:,}")
    print(f"  linhas curtas (<=60)   : {linhas_curtas:,}  (preservadas sem alteração)")
    print(f"  linhas longas (>60)    : {linhas_longas:,}")
    print(f"  linhas longas mantidas : {linhas_mantidas:,}")
    print(f"  linhas aparadas        : {contadores['aparada']:,}")
    print(f"  linhas descartadas     : {linhas_longas - linhas_mantidas:,}")
    print(f"  palavras antes (longas): {palavras_antes:,}")
    print(f"  palavras depois        : {palavras_depois:,}")
    if palavras_antes:
        print(f"  retenção de palavras   : {palavras_depois / palavras_antes * 100:.2f}%")
    print(f"  bytes entrada          : {bytes_entrada / 1e9:.2f} GB")
    if not args.preview:
        print(f"  bytes saída            : {bytes_saida / 1e9:.2f} GB")
    print(f"  tempo                  : {duracao:.1f} s")
    print("\n  regras acionadas:")
    for nome, valor in contadores.most_common():
        print(f"    {nome:16s} {valor:>10,}")

    if args.preview:
        imprimir_exemplos(exemplos)
    else:
        meta = {
            "entrada": str(args.entrada),
            "saida": str(args.saida),
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "retomado": retomado,
            "linhas_ja_processadas": linhas_ja,
            "palavras_ja_no_arquivo": palavras_ja,
            "linhas_totais_arquivo": linhas_ja + linhas_lidas,
            "linhas_lidas_nesta_execucao": linhas_lidas,
            "linhas_lidas": linhas_lidas,
            "linhas_em_branco": linhas_em_branco,
            "linhas_curtas_preservadas": linhas_curtas,
            "linhas_longas": linhas_longas,
            "linhas_longas_mantidas": linhas_mantidas,
            "linhas_aparadas": contadores["aparada"],
            "linhas_descartadas": linhas_longas - linhas_mantidas,
            "palavras_antes_linhas_longas": palavras_antes,
            "palavras_depois_linhas_longas": palavras_depois,
            "retencao_palavras_pct": round(palavras_depois / palavras_antes * 100, 2) if palavras_antes else None,
            "bytes_entrada": bytes_entrada,
            "bytes_saida": bytes_saida,
            "duracao_s": round(duracao, 1),
            "regras": dict(contadores),
        }
        args.meta.parent.mkdir(parents=True, exist_ok=True)
        with open(args.meta, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)
            mf.write("\n")
        print(f"\n  meta gravado em        : {args.meta}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
