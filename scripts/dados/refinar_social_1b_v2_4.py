#!/usr/bin/env python3
# scripts/dados/refinar_social_1b_v2_4.py
"""Passe cirurgico v2.4 sobre linhas ja limpas: descarte, sufixo e inline.

Mudancas da v2.3 para a v2.4:
  - novos marcadores de arquivo de blog, widgets Blogger, metadados de post,
    filtros imobiliarios, SERP/paginacao, classificados/rodapes, contrato e
    breadcrumbs de distancia;
  - "Publicidade" corta antes do primeiro bloco de listing/navegacao;
  - galeria ("2 de 3" + legenda Getty repetida) e removida por inline;
  - protecao reforcada contra marcador no meio de frase;
  - descarte continua SO para spam/sexual/SEO/lixo e nunca por tamanho.

Uso (teste em blocos):
  python3 scripts/dados/refinar_social_1b_v2_4.py \
      --entrada /tmp/opencode/revisao_40_estratificada.txt \
      --saida   /tmp/opencode/v2_4_teste40_saida.txt \
      --log     /tmp/opencode/v2_4_teste40_log.tsv

Uso (corpus, uma linha por documento):
  python3 scripts/dados/refinar_social_1b_v2_4.py \
      --entrada corpus.txt --saida corpus_v2_4.txt --log v2_4.tsv --formato linhas

Este script NAO tem caminho padrao para o corpus de 1B: --entrada, --saida e
--log sao obrigatorios, para evitar execucao acidental sobre o arquivo grande.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

VERSAO = "2.4"

# ---------------------------------------------------------------------------
# Limiares
# ---------------------------------------------------------------------------
MIN_PALAVRAS_APOS_TRUNCAR = 30
MIN_PALAVRAS_INLINE = 30

# ---------------------------------------------------------------------------
# Spam / sexual / SEO
# ---------------------------------------------------------------------------
# Termos explicitos so contam em conjunto: uma ocorrencia isolada pode ser
# assunto legitimo (saude, direito, etc.).
RE_SPAM_FRASES = re.compile(
    r"(?i)\b(?:abra o menu do app|assinar o youtube|assine o youtube|"
    r"nao perca tempo e confira|material adulto|videos pornos?|"
    r"conteudo adulto|filmes pornos?|sexo videos?)\b"
)
RE_SPAM_TERMOS = re.compile(
    r"(?i)\b(?:putinha|pelada|gostoso|gostosa|fudendo|goze|gozar|"
    r"porno|pornos|pornografia|xxx|sexo|sexos)\b"
)
# Termos que, sozinhos, ja sao sinal forte de spam adulto.  "gostoso" e
# "sexo" ficam de fora para nao derrubar receita ou texto de saude.
RE_SPAM_FORTES = re.compile(
    r"(?i)\b(?:putinha|pelada|porno|pornos|pornografia|xxx|fudendo|"
    r"goze|gozar)\b"
)

# Lixo de UI/SEO puro (wiki, pagina de edicao, rodape de software).  Nao e
# criterio de tamanho: exige pelo menos 3 sinais fortes distintos.
RE_LIXO_UI = [
    re.compile(r"(?i)\bRSS feed\b"),
    re.compile(r"(?i)\bpage revision\b"),
    re.compile(r"(?i)\bSite tools\b"),
    re.compile(r"(?i)\bTerms of Service\b"),
    re.compile(r"(?i)\bReport a bug\b"),
    re.compile(r"(?i)\bFlag as objectionable\b"),
    re.compile(r"(?i)\bPowered by\b"),
    re.compile(r"(?i)\bClick here to edit\b"),
    re.compile(r"(?i)\btoggle editing\b"),
    re.compile(r"(?i)\bWatch headings\b"),
    re.compile(r"(?i)\bCreative Commons\b"),
]


# ---------------------------------------------------------------------------
# Marcadores de sufixo
# ---------------------------------------------------------------------------
# A lista obrigatoria do briefing + variantes que apareceram na amostra.
# (nome, regex).  A ordem nao importa; o script escolhe a ocorrencia mais cedo.
SUFFIX_MARKERS: list[tuple[str, re.Pattern[str]]] = [
    ("tags", re.compile(r"\bTags\b")),
    ("veja_tambem", re.compile(r"\bVeja tamb[eé]m\b", re.IGNORECASE)),
    ("leia_tambem", re.compile(r"\bLeia tamb[eé]m\b", re.IGNORECASE)),
    ("compartilhe", re.compile(r"\bCompartilhe\b", re.IGNORECASE)),
    ("publicidade", re.compile(r"\bPublicidade\b", re.IGNORECASE)),
    # So plural/frases de UI: "Comentario Biblico Adventista" (citacao) nao
    # pode ser confundido com "Comentarios" de rodape.
    ("comentarios", re.compile(
        r"\bComent[aá]rios\b|\bComments?\b|\bSem coment[aá]rios\b|"
        r"\bPostar um coment[aá]rio\b", re.IGNORECASE)),
    ("acompanhe_redes", re.compile(
        r"\bAcompanhe nossas redes sociais\b", re.IGNORECASE)),
    ("mobile_menu", re.compile(r"\bMobile menu\b", re.IGNORECASE)),
    ("pagina_inicial", re.compile(r"\bP[aá]gina inicial\b", re.IGNORECASE)),
    ("powered_by", re.compile(r"\bPowered by\b", re.IGNORECASE)),
    # Variantes observadas na amostra de 40 (documentadas no relatorio).
    ("publicacoes_relacionadas", re.compile(
        r"\bPublica[cç][oõ]es relacionadas\b", re.IGNORECASE)),
    ("para_participar", re.compile(
        r"\bPara participar dos grupos abaixo\b", re.IGNORECASE)),
    ("anterior_seguinte", re.compile(
        r"\bAnterior(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ])|\bSeguinte(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ])")),
    ("mais_lidos", re.compile(r"\bMAIS LIDOS\b")),
    ("mensagens_recentes", re.compile(
        r"\bMensagens (?:mais )?(?:recentes|antigas)\b", re.IGNORECASE)),
    # "Seguidores" so conta como cabecalho de sidebar (maiuscula); a palavra
    # no meio de uma frase ("617 mil seguidores nas redes") nao e UI.
    ("seguidores", re.compile(r"\bSeguidores\b")),
    ("arquivo_blog", re.compile(r"\bArquivo do blog\b", re.IGNORECASE)),
    ("preco", re.compile(r"R\$\s*\d")),
    ("contatar_detalhes", re.compile(
        r"\bContatar ver detalhes\b", re.IGNORECASE)),
    # "Destaque" e "Sobre Nos" ficaram de fora: sao palavras comuns de prosa
    # ("Nesta edicao destaque tambem...", "derramando bencaos sobre nos") e
    # corta-las destroi conteudo.  O chrome de anuncio ja e pego por R$/marcar
    # favorito/contatar detalhes.
    ("marcar_favorito", re.compile(
        r"\bMarcar como favorito\b|\bRetirar dos favoritos\b", re.IGNORECASE)),
    ("agende_visita", re.compile(r"\bAgende uma Visita!?", re.IGNORECASE)),
    ("autor_details", re.compile(r"\bAuthor Details\b", re.IGNORECASE)),
    ("anuncie", re.compile(r"\bANUNCIE\b", re.IGNORECASE)),
    ("socialize", re.compile(r"\bSocialize\b", re.IGNORECASE)),
    ("curta_a_gente", re.compile(r"\bCURTA A GENTE\b", re.IGNORECASE)),
    ("arquivo_pop", re.compile(r"\bARQUIVO POP\b", re.IGNORECASE)),
    ("rss_feed", re.compile(r"\bRSS feed\b", re.IGNORECASE)),
    # --- v2.4: arquivo de blog / mes-contagem -------------------------------
    # "Arquivo" sozinho e palavra comum; so vira marcador quando seguido de
    # lista de meses/anos, que e o formato do widget.
    ("arquivo_widget", re.compile(
        r"\bArquivo\b(?=\s*(?:[►▶▸▼▾]|"
        r"(?:Janeiro|Fevereiro|Mar[cç]o|Abril|Maio|Junho|Julho|Agosto|"
        r"Setembro|Outubro|Novembro|Dezembro)\s*\(\d+\)|\d{4}\s*\())")),
    ("arquivo_mes", re.compile(
        r"(?:[►▶▸▼▾]\s*)?\b(?:Janeiro|Fevereiro|Mar[cç]o|Abril|Maio|"
        r"Junho|Julho|Agosto|Setembro|Outubro|Novembro|Dezembro)\s*"
        r"\(\d+\)", re.IGNORECASE)),
    ("arquivo_ano", re.compile(r"[▼▾]\s*\d{4}\s*\(\d+\)")),
    # --- v2.4: widgets Blogger ---------------------------------------------
    ("blogger_more_vert", re.compile(r"\bmore_vert\b")),
    ("blogger_settings", re.compile(r"\bsettings_ethernet\b")),
    ("blogger_close", re.compile(r"\bclose\b")),
    ("leia_mais", re.compile(r"\bLeia Mais\b", re.IGNORECASE)),
    ("tecnologia_blogger", re.compile(
        r"\b(?:Com )?[Tt]ecnologia do Blogger\b")),
    ("imagens_modelo", re.compile(r"\bImagens do modelo por\b", re.IGNORECASE)),
    ("denunciar_abuso", re.compile(r"\bDenunciar abuso\b", re.IGNORECASE)),
    ("tambem_twitter", re.compile(r"\bTamb[eé]m no Twitter\b", re.IGNORECASE)),
    ("tweets_de", re.compile(r"\bTweets de\b", re.IGNORECASE)),
    ("total_visualizacoes", re.compile(
        r"\bN[uú]mero total de visualiza[cç][oõ]es\b", re.IGNORECASE)),
    ("translator", re.compile(r"\bTranslator\b")),
    ("mail_blog", re.compile(r"\bMAIL DO BLOGUE\b", re.IGNORECASE)),
    # --- v2.4: metadados de post -------------------------------------------
    ("arquivado_em", re.compile(r"\bArquivad[oa] em\b", re.IGNORECASE)),
    ("marcado_como", re.compile(r"\bMarcad[oa] como\b", re.IGNORECASE)),
    ("publicada_por", re.compile(r"\bPublicad[ao] por\b", re.IGNORECASE)),
    ("reaccoes", re.compile(r"\bReac[cç][oõ]es\s*:", re.IGNORECASE)),
    ("data_hora_mid", re.compile(
        r"\b\d{1,2}[/.]\d{1,2}[/.]\d{2,4}\s*[·•]\s*\d{1,2}[:h]\d{2}\b")),
    ("replies", re.compile(r"\b\d+\s+repl(?:y|ies)\b", re.IGNORECASE)),
    ("replied_topico", re.compile(
        r"\breplied to um t[oó]pico no f[oó]rum\b", re.IGNORECASE)),
    # --- v2.4: UI de filtros imobiliarios e busca ---------------------------
    ("data_publicacao", re.compile(
        r"\bData de publica[cç][aã]o\b", re.IGNORECASE)),
    ("filtrar", re.compile(r"\bFiltrar\b")),
    ("lista_mapa", re.compile(r"\bLista Mapa\b", re.IGNORECASE)),
    ("filtros_aplicados", re.compile(r"\bFiltros aplicados\b", re.IGNORECASE)),
    ("apagar_filtros", re.compile(r"\bApagar filtros\b", re.IGNORECASE)),
    ("mensaje_error", re.compile(r"\bMensaje de error\b", re.IGNORECASE)),
    ("super_destaque", re.compile(r"\bSuper destaque\b", re.IGNORECASE)),
    ("guarita", re.compile(r"\bGuarita\s*\(\d+\)")),
    # "Destaque" volta case-sensitive e so com contexto de listing.
    ("destaque", re.compile(r"\bDestaque\b")),
    # --- v2.4: paginacao / SERP --------------------------------------------
    ("paginacao", re.compile(
        r"\b\d+\s*-\s*\d+\s+de\s+\d+\s+(?:artigos|resultados)\b",
        re.IGNORECASE)),
    ("mais_detalhes", re.compile(r"\bMais detalhes\b", re.IGNORECASE)),
    # --- v2.4: classificados / rodapes -------------------------------------
    ("cadastre_minha_conta", re.compile(
        r"\bcadastre-se minha conta\b", re.IGNORECASE)),
    ("publicar_anuncio", re.compile(
        r"\bPUBLICAR UM AN[UÚ]NCIO\b", re.IGNORECASE)),
    ("relatar_erro", re.compile(r"\brelatar um erro\b", re.IGNORECASE)),
    ("termos_uso", re.compile(r"\btermos de uso\b", re.IGNORECASE)),
    ("pesquisar_cidade", re.compile(
        r"\bpesquisar por cidade\b", re.IGNORECASE)),
    ("buscador_google", re.compile(r"\bBuscador Google\b", re.IGNORECASE)),
    ("publicacoes_recentes", re.compile(
        r"\bPublica[cç][oõ]es recentes\b", re.IGNORECASE)),
    ("nuvem_de", re.compile(r"\bNuvem de\b", re.IGNORECASE)),
    ("release", re.compile(r"\bRelease\b")),
    # --- v2.4: contrato / assinatura ---------------------------------------
    ("contrato_crea", re.compile(r"\bCREA\s*n[ºo°]?\b", re.IGNORECASE)),
    ("protocolo_registro", re.compile(
        r"\bProtocolo de registro\b", re.IGNORECASE)),
    ("cartorio", re.compile(r"\bCart[oó]rio do\b", re.IGNORECASE)),
    ("promitente_vendedora", re.compile(
        r"\bPROMITENTE VENDEDORA\b", re.IGNORECASE)),
    # --- v2.4: breadcrumbs de distancia ------------------------------------
    ("distancia_cidades", re.compile(
        r"\bDist[aâ]ncia entre cidades\s*[›>]", re.IGNORECASE)),
    ("distancia_reta", re.compile(
        r"\bDist[aâ]ncia em linha reta\b", re.IGNORECASE)),
    ("tempo_conducao", re.compile(
        r"\bTempo de condu[cç][aã]o estimado\b", re.IGNORECASE)),
]

# Widgets que confirmam que "close" e botao de interface, nao prosa inglesa.
RE_WIDGET_BLOGGER = re.compile(
    r"(?i)\b(?:more_vert|settings_ethernet|Leia Mais|Tecnologia do Blogger|"
    r"Imagens do modelo por|Denunciar abuso|Tweets de|MAIL DO BLOGUE)\b"
)
# Contexto de listing imobiliario/classificado (sem a propria palavra
# "destaque", para nao validar qualquer ocorrencia).
RE_CONTEXTO_LISTING = re.compile(
    r"(?i)\b(?:R\$|quarto|quartos|banheiro|banheiros|contatar|favorito|"
    r"anunciante|endere[cç]o|m²|venda|aluguel|whatsapp|fone|guarita|"
    r"super destaque|data de publica[cç][aã]o|filtrar|lista mapa|"
    r"filtros aplicados|apagar filtros)\b"
)
# Marcadores de contrato so valem quando ha bloco de assinatura adiante.
RE_BLOCO_ASSINATURA = re.compile(
    r"(?i)\b(?:assinatura|assinado|testemunha|CPF|CNPJ|RG|"
    r"respons[aá]vel t[eé]cnico|credenciado)\b|"
    r"\d{3}\.\d{3}\.\d{3}-\d{2}"
)
# Inicio de bloco de listing/navegacao usado para antecipar o corte de
# "Publicidade".
RE_INICIO_LISTING: list[re.Pattern[str]] = [
    re.compile(r"(?i)\bcadastre-se minha conta\b"),
    re.compile(r"(?i)\bPUBLICAR UM AN[UÚ]NCIO\b"),
    re.compile(r"(?i)\bFiltros aplicados\b"),
    re.compile(r"(?i)\bLista Mapa\b"),
    re.compile(r"(?i)\bData de publica[cç][aã]o\b"),
    re.compile(r"(?i)\bpesquisar por cidade\b"),
    re.compile(r"(?i)\bBuscador Google\b"),
    re.compile(r"(?i)\bPublica[cç][oõ]es recentes\b"),
    re.compile(r"(?i)\bNuvem de\b"),
    re.compile(r"(?i)\bGuarita\s*\(\d+\)\b"),
]

# Marcadores que, no inicio da linha, indicam bloco de menu/contato.
RE_PREFIXO_CHROME = re.compile(
    r"(?i)^\s*(?:Mobile menu\b|"
    r".{0,80}?\bFone/Whatsapp\b|"
    r".{0,80}?\bHome\b.{0,40}?\bSiteMap\b)"
)
# Inicio de frase de prosa usado depois de um bloco de menu/contato.
RE_INICIO_PROSA = re.compile(
    r"\b(?:O|A|Os|As|Este|Esta|Esse|Essa|Trata-se|É|Foi|Há|Tem|Possui|"
    r"Oferece|Localizado|Encontre|Informam|Comunica|Neste|No|Na)\s+"
    r"[A-ZÁÉÍÓÚÂÊÔÃÕÇ]"
)

# ---------------------------------------------------------------------------
# Padroes inline
# ---------------------------------------------------------------------------
RE_ULTIMA_EDICAO = re.compile(
    r"(?i)\b[ÚU]ltima edi[cç][aã]o por\b.{0,160}?\beditado\s+\d+\s+"
    r"vez(?:\(es\)|es)?\)?"
)
RE_BLOG_DATA = re.compile(
    r"(?i)\bblog\s+(?:domingo|segunda(?:-feira)?|ter[cç]a(?:-feira)?|"
    r"quarta(?:-feira)?|quinta(?:-feira)?|sexta(?:-feira)?|s[aá]bado),?\s+"
    r"[a-zà-ú]+\s+\d{1,2},?\s+\d{4}"
)
# "Leia tambem: <titulo>" seguido de outra frase de prosa.
RE_LEIA_TAMBEM_INLINE = re.compile(
    r"\bLeia tamb[eé]m:\s*(.{10,160}?)(?=\s+(?:Desde|Segundo|Al[eé]m|"
    r"Contudo|Entretanto|No entanto|Ainda|Com|Em|Os|As|O|A)\s+[a-zà-ú])"
)
INLINE_PATTERNS = [
    ("ultima_edicao", RE_ULTIMA_EDICAO),
    ("blog_data", RE_BLOG_DATA),
    ("leia_tambem_inline", RE_LEIA_TAMBEM_INLINE),
]

# Galeria: contador "2 de 3" seguido de legenda com "Foto:"; e legenda Getty
# repetida.  A legenda so e removida quando aparece 2+ vezes (caso 022).
RE_GALERIA_CONTADOR = re.compile(
    r"\b\d+\s+de\s+\d+\b(?=\s+[^.!?]{0,220}?\bFoto:)", re.IGNORECASE)
RE_LEGENDA_GETTY = re.compile(
    r"(?i)\bFoto:\s*[^.!?]{1,200}?(?:Getty Images|Getty|/[A-Z][^.!?]{0,80})"
)

# Agregador de noticias: segundo titulo seguido de " - dd/mm/aaaa - ".
RE_TITULO_DATA = re.compile(
    r"(?P<titulo>[A-ZÁÉÍÓÚÂÊÔÃÕÇ][^.!?]{15,140}?)\s+-\s+"
    r"\d{1,2}/\d{1,2}/\d{4}\s+-"
)

# Cabecalho de forum: data extensa usada como ancora da repeticao.
RE_DATA_EXTENSA = re.compile(
    r"(?i)\b(?:domingo|segunda(?:-feira)?|ter[cç]a(?:-feira)?|"
    r"quarta(?:-feira)?|quinta(?:-feira)?|sexta(?:-feira)?|s[aá]bado)"
    r"[^.]{0,40}?\d{1,2}[^.]{0,40}?\d{4}\b"
)
RE_TOKEN = re.compile(r"\S+")

# Heuristica para "o sufixo removido contem uma frase de conteudo".
RE_VERBO = re.compile(
    r"(?i)\b(?:é|foi|são|foram|será|serão|era|eram|tem|têm|tinha|"
    r"possuía|possui|pode|podem|faz|fazem|fez|está|estão|estava|há|"
    r"havia|oferece|oferecem|fica|ficam|trata-se|trata|recebe|recebem|"
    r"conta|contam|vem|vêm|deve|devem|irá|irão|passa|passam|começa|"
    r"começam|suspende|suspender|opta|optou|deverá|deverão)\b"
)
RE_CONTEXTO_NAV = re.compile(
    r"(?i)\b(?:R\$|quarto|quartos|banheiro|banheiros|contatar|destaque|"
    r"favorito|anunciante|endereço|m²|venda|aluguel|whatsapp|fone|home|"
    r"sitemap|menu|comentário|comentários|publicidade|rss|tags|veja também|"
    r"leia também|compartilhe|acompanhe|siga|inscreva|assine|seguidores|"
    r"arquivo|perfil|quem sou(?:mos)?|contato|participar|grupos|página|"
    r"inscrição|clicar|propaganda)\b"
)

# ---------------------------------------------------------------------------
# Estruturas
# ---------------------------------------------------------------------------
HEADER_BLOCO = re.compile(
    r"^===== ITEM (\d+) \| amostra (\d+) \| ([CML]) \| (\d+) palavras =====$"
)
HEADER_LINHA = re.compile(
    r"^===== LINHA (\d+) \((\d+) palavras\) =====$"
)


def id_do_header(linha: str) -> str | None:
    """ID a partir do cabecalho de bloco; None se nao for cabecalho."""
    m = HEADER_BLOCO.match(linha)
    if m:
        return f"ITEM {int(m.group(1)):02d}"
    m = HEADER_LINHA.match(linha)
    if m:
        return f"LINHA {int(m.group(1)):03d}"
    return None


@dataclass
class Resultado:
    texto: str
    operacao: str = "nenhuma"          # desc | sufixo | inline | nenhuma
    removido: str = ""
    antes: int = 0
    depois: int = 0
    duvida: bool = False
    duvida_motivos: list[str] = field(default_factory=list)


def normalizar_espacos(texto: str) -> str:
    texto = texto.strip()
    texto = re.sub(r"[ \t\u00a0]+", " ", texto)
    texto = re.sub(r"\s+([,;:!?])", r"\1", texto)
    # Ponto final simples: remove o espaco anterior. Nao mexe em reticencias
    # ("..." ou " . . ."), que sao conteudo legitimo.
    texto = re.sub(r"(?<!\.)\s+\.(?!\.)", ".", texto)
    texto = re.sub(r"([,;:!?])\1+", r"\1", texto)
    return texto.strip()


def contar_palavras(texto: str) -> int:
    return len(texto.split())


def parece_meio_de_frase(antes: str, depois: str) -> bool:
    """Protecao do briefing: marcador no meio de frase legitima."""
    antes = antes.rstrip()
    if not antes:
        return False
    # Primeira pontuacao relevante depois do marcador.
    m = re.search(r"[,.;:!?]", depois[:80])
    if not m:
        return False
    pontuacao = m.group(0)
    if pontuacao not in ",.":
        return False
    cauda = depois[m.end():].lstrip()
    if not cauda:
        return False
    # Se a frase continua em minusculas por muitas palavras, e prosa.
    if cauda[0].islower() and contar_palavras(cauda) >= 8:
        return True
    # Regra literal: minuscula antes + pontuacao logo depois do marcador.
    if antes[-1].islower() and m.start() <= 3:
        return True
    return False


def candidatos_sufixo(texto: str) -> list[tuple[int, str, str, str | None]]:
    """Retorna (posicao, nome, marcador, motivo_duvida) ordenado por posicao."""
    saida: list[tuple[int, str, str, str | None]] = []
    for nome, rx in SUFFIX_MARKERS:
        for m in rx.finditer(texto):
            inicio = m.start()
            # Marcador no comeco e candidato a catalogo; o corte de sufixo
            # sera barrado pela protecao de 30 palavras se nao sobrar prosa.
            # "Leia tambem: <titulo>" no meio e tratado pelo passe inline.
            if nome == "leia_tambem" and RE_LEIA_TAMBEM_INLINE.match(
                    texto, inicio):
                continue
            # "R$" no meio de prosa ("o valor e R$ 1550") nao e bloco de
            # anuncio; so vale se vier acompanhado de contexto de listing.
            if nome == "preco" and not RE_CONTEXTO_NAV.search(
                    texto[inicio + 3:inicio + 110]):
                continue
            motivo = None
            if texto[inicio].islower() and parece_meio_de_frase(
                    texto[:inicio], texto[inicio:]):
                motivo = "marcador_no_meio_de_frase"
            saida.append((inicio, nome, m.group(0), motivo))
    return sorted(saida, key=lambda x: x[0])


def primeiro_inicio_listagem(texto: str) -> int | None:
    """Posicao do primeiro marcador de inicio de bloco de listagem/navegacao.

    Usado para antecipar o corte de "Publicidade": em vez de cortar no
    proprio "publicidade", corta antes do bloco de listing que vem logo
    antes (caso 027: "cadastre-se minha conta" abre o bloco).
    """
    melhor: int | None = None
    for rx in RE_INICIO_LISTING:
        m = rx.search(texto)
        if m and (melhor is None or m.start() < melhor):
            melhor = m.start()
    return melhor


def melhor_corte_sufixo(texto: str) -> tuple[int | None, str, list[str]]:
    """Escolhe o primeiro marcador de sufixo que preserve >= 30 palavras.

    Marcadores protegidos (no meio de frase) e marcadores que deixariam menos
    de 30 palavras sao PULADOS, nao encerram a busca: um marcador tardio pode
    preservar a prosa (caso do item 09).  Retorna
    (posicao|None, nome_marcador, motivos_descartados).

    Regra especial "Publicidade" (caso 027): se o candidato for "publicidade"
    e houver um bloco de listagem/navegacao antes dela, corta no inicio desse
    bloco (preservando apenas o texto antes do listing).  Se isso deixar < 30
    palavras, pula o "publicidade" e continua a busca.
    """
    motivos: list[str] = []
    for inicio, nome, _marcador, motivo in candidatos_sufixo(texto):
        if motivo:
            motivos.append(f"{nome}:{motivo}")
            continue
        prefixo = texto[:inicio]
        n_prefixo = contar_palavras(prefixo)

        if nome == "publicidade":
            ini_list = primeiro_inicio_listagem(texto)
            if ini_list is not None and ini_list < inicio:
                # Ha bloco de listagem antes do "publicidade": corta nele,
                # mas so se sobrar pelo menos 30 palavras antes do listagem.
                n_list = contar_palavras(texto[:ini_list])
                if n_list >= MIN_PALAVRAS_APOS_TRUNCAR:
                    return ini_list, "inicio_listagem_antes_publicidade", motivos
                # Senão, sobraria < 30: nao corte aqui (manter + duvida).
                motivos.append(
                    f"publicidade:listagem_antes_restariam_{n_list}_palavras"
                )
                continue

        if n_prefixo < MIN_PALAVRAS_APOS_TRUNCAR:
            motivos.append(f"{nome}:restariam_{n_prefixo}_palavras")
            continue
        return inicio, nome, motivos
    return None, "", motivos


def aplicar_inline(texto: str) -> tuple[str, list[str], list[str], bool]:
    """Remove padroes inline. Retorna (texto, removidos, motivos, duvida)."""
    removidos: list[str] = []
    motivos: list[str] = []
    duvida = False
    for nome, rx in INLINE_PATTERNS:
        for m in list(rx.finditer(texto)):
            trecho = m.group(0)
            tentativa = normalizar_espacos(texto[:m.start()] + " " +
                                           texto[m.end():])
            if contar_palavras(tentativa) < MIN_PALAVRAS_INLINE:
                duvida = True
                motivos.append(
                    f"{nome}_restariam_{contar_palavras(tentativa)}_palavras"
                )
                continue
            texto = tentativa
            removidos.append(trecho)
    return texto, removidos, motivos, duvida


def remover_galeria(texto: str) -> tuple[str, str, bool, str | None]:
    """Remove contador de galeria "N de M" + legendas Getty repetidas.

    Caso tipico (item 022):
      "...garantiu Whiting. 2 de 3 Charlie Whiting ... Foto: Mark Thompson/
      Getty Images Charlie Whiting ... Foto: Mark Thompson/Getty Images No
      começo do ano..."
    Remove so o bloco da galeria (contador + legendas repetidas), preservando
    o resto do artigo.  Tratamento inline (nao sufixo): nao apaga o restante.
    """
    m_contador = RE_GALERIA_CONTADOR.search(texto)
    if not m_contador:
        return texto, "", False, None
    inicio = m_contador.start()
    # A partir do contador, consume legendas "Foto: ... Getty Images" (1+).
    fim = m_contador.end()
    espaco = ""
    if fim < len(texto) and texto[fim] == " ":
        espaco = " "
        fim += 1
    consumiu = False
    pos = fim
    while True:
        mg = RE_LEGENDA_GETTY.match(texto, pos)
        if not mg:
            break
        consumiu = True
        fim = mg.end()
        # espaco separador entre legendas repetidas
        if fim < len(texto) and texto[fim] == " ":
            fim += 1
        pos = fim
    if not consumiu:
        return texto, "", False, None
    # So remove se houver ao menos 2 legendas (repeticao) ou se o bloco for
    # claramente chrome de galeria.
    n_legendas = len(RE_LEGENDA_GETTY.findall(texto[inicio:fim]))
    if n_legendas < 2:
        return texto, "", False, None
    removido = texto[inicio:fim]
    novo = normalizar_espacos(texto[:inicio] + " " + texto[fim:])
    if contar_palavras(novo) < MIN_PALAVRAS_INLINE:
        return texto, "", True, (
            f"galeria_restariam_{contar_palavras(novo)}_palavras"
        )
    return novo, removido, False, None


def remover_prefixo_chrome(texto: str) -> tuple[str, str, bool, str | None]:
    """Remove bloco de menu/contato no inicio, mantendo a prosa."""
    m = RE_PREFIXO_CHROME.match(texto)
    if not m:
        return texto, "", False, None
    inicio_prosa = None
    for pm in RE_INICIO_PROSA.finditer(texto, m.end()):
        # Evita casar dentro do proprio bloco de menu.
        if pm.start() > m.end():
            inicio_prosa = pm.start()
            break
    if inicio_prosa is None:
        return texto, "", False, None
    prefixo = texto[:inicio_prosa]
    novo = normalizar_espacos(texto[inicio_prosa:])
    if contar_palavras(novo) < MIN_PALAVRAS_APOS_TRUNCAR:
        return texto, "", True, (
            f"prefixo_restariam_{contar_palavras(novo)}_palavras"
        )
    return novo, prefixo, False, None


def detectar_lixo_ui(texto: str) -> str | None:
    """Descarte SO por lixo de UI/SEO com >= 3 sinais fortes distintos.

    Nao olha tamanho: um wiki curto ou um rodape de software e descartado
    pelos sinais, nunca pela contagem de palavras.
    """
    sinais = sum(1 for rx in RE_LIXO_UI if rx.search(texto))
    if sinais >= 3:
        return f"lixo_ui_{sinais}_sinais"
    return None


def detectar_agregador(texto: str) -> tuple[int | None, str]:
    """Detecta agregador com duas noticias separadas por "Publicidade".

    Quando ha >= 2 ocorrencias de "Publicidade" e um segundo titulo no
    formato "<titulo> - dd/mm/aaaa - ...", prefere cortar no inicio da
    segunda noticia em vez de cortar no primeiro "Publicidade".
    """
    pubs = list(re.finditer(r"\bPublicidade\b", texto, re.IGNORECASE))
    if len(pubs) < 2:
        return None, ""
    for m in RE_TITULO_DATA.finditer(texto):
        if m.start("titulo") > pubs[0].start():
            return m.start("titulo"), "agregador_segunda_noticia"
    return None, ""


def remover_cabecalho_forum(
    texto: str,
) -> tuple[str, str, bool, str | None]:
    """Remove cabecalho de forum repetido, mantendo uma ocorrencia do titulo.

    Caso tipico (item 22):
      "<titulo> <titulo repetido> <titulo do topico> <dia-da-semana, data>
       <titulo do topico> <autor - cargo> <primeira mensagem>"
    O corte comeca na segunda ocorrencia da semente inicial e vai ate depois
    da data, do titulo pos-data e do autor (se houver saudacao).
    """
    m_data = RE_DATA_EXTENSA.search(texto[:300])
    if not m_data:
        return texto, "", False, None
    cabeca = texto[:m_data.start()]
    m_colon = re.search(r":", cabeca[:80])
    if m_colon and m_colon.start() >= 4:
        semente = cabeca[:m_colon.start()].strip()
        titulo_topico = cabeca[m_colon.end():].strip()
    else:
        palavras = cabeca.split()
        if len(palavras) < 3:
            return texto, "", False, None
        semente = " ".join(palavras[:3])
        titulo_topico = ""

    if len(semente) < 6:
        return texto, "", False, None
    segunda = texto.find(semente, len(semente))
    if segunda < 0 or segunda > m_data.start():
        return texto, "", False, None

    fim = m_data.end()
    # Repeticao do titulo do topico depois da data.
    if titulo_topico:
        pos_titulo = texto.find(titulo_topico, fim)
        if 0 <= pos_titulo <= fim + 80:
            fim = pos_titulo + len(titulo_topico)
    # Saudacao marca o inicio da primeira mensagem; o autor/breadcrumb que
    # vem antes dela e chrome.
    m_saudacao = re.search(
        r"(?i)\b(?:boa tarde|bom dia|boa noite|ol[aá]|oi|ei|"
        r"prezad[oa]s?|caros?)\b",
        texto[fim:fim + 160],
    )
    if m_saudacao:
        fim += m_saudacao.start()

    removido = texto[segunda:fim]
    novo = normalizar_espacos(texto[:segunda] + " " + texto[fim:])
    if contar_palavras(novo) < MIN_PALAVRAS_APOS_TRUNCAR:
        return texto, "", True, (
            f"cabecalho_forum_restariam_{contar_palavras(novo)}_palavras"
        )
    return novo, removido, False, None


def contem_frase_conteudo(removido: str) -> bool:
    """Heuristica: o trecho removido tem prosa de conteudo, nao so chrome.

    Muitos termos de navegacao indicam rodape/listing; nesse caso nao marca
    duvida mesmo que haja um verbo solto.  Caso contrario, um verbo de prosa
    e sinal suficiente (ex.: "INCENTIVE A PROSPERIDADE ... faz coisas boas").
    """
    if not removido:
        return False
    if len(RE_CONTEXTO_NAV.findall(removido)) >= 3:
        return False
    return bool(RE_VERBO.search(removido))


def detectar_spam(texto: str) -> str | None:
    frases = RE_SPAM_FRASES.findall(texto)
    termos = RE_SPAM_TERMOS.findall(texto)
    fortes = RE_SPAM_FORTES.findall(texto)
    if frases:
        return "spam_sexual_ou_seo_frase"
    # Um termo forte + outro explicito, ou quatro termos explicitos, evita
    # falso positivo em receita ("frango gostoso") ou texto de saude.
    if fortes and len(termos) >= 2:
        return "spam_sexual_ou_seo_termos"
    if len(termos) >= 4:
        return "spam_sexual_ou_seo_termos"
    return None


def processar_linha(texto: str) -> Resultado:
    texto = texto.strip()
    antes = contar_palavras(texto)
    if not texto:
        return Resultado(texto="", operacao="nenhuma", antes=0, depois=0)

    # A) descarte SO por conteudo: spam/sexual/SEO ou lixo de UI ---------------
    motivo_desc = detectar_spam(texto) or detectar_lixo_ui(texto)
    if motivo_desc:
        return Resultado(
            texto="", operacao="desc", removido=texto,
            antes=antes, depois=0, duvida=False,
            duvida_motivos=[motivo_desc],
        )

    t = texto
    removidos: list[str] = []
    duvidas: list[str] = []
    houve_sufixo = False
    houve_inline = False

    # B1) cabecalho de forum repetido (remocao inline no inicio) --------------
    t_forum, removido_forum, duvida_forum, motivo_forum = \
        remover_cabecalho_forum(t)
    if duvida_forum:
        duvidas.append(motivo_forum or "cabecalho_forum_protegido")
    elif removido_forum:
        removidos.append(removido_forum)
        t = t_forum
        houve_inline = True

    # B2) prefixo de menu/contato ---------------------------------------------
    t_prefixo, prefixo, duvida_prefixo, motivo_prefixo = \
        remover_prefixo_chrome(t)
    if duvida_prefixo:
        duvidas.append(motivo_prefixo or "prefixo_protegido")
    elif prefixo:
        removidos.append(prefixo)
        t = t_prefixo
        houve_inline = True

    # B3) agregador (prefere o inicio da segunda noticia a "Publicidade") ----
    corte_agregador, motivo_agregador = detectar_agregador(t)
    if corte_agregador is not None:
        n_prefixo = contar_palavras(t[:corte_agregador])
        if n_prefixo >= MIN_PALAVRAS_APOS_TRUNCAR:
            removidos.append(t[corte_agregador:])
            t = normalizar_espacos(t[:corte_agregador])
            houve_sufixo = True
            duvidas.append(motivo_agregador)
        else:
            duvidas.append(
                f"{motivo_agregador}:restariam_{n_prefixo}_palavras"
            )

    # B4) sufixo --------------------------------------------------------------
    if corte_agregador is None:
        corte, nome_marcador, motivos_sufixo = melhor_corte_sufixo(t)
        if corte is not None:
            removido = t[corte:]
            if contem_frase_conteudo(removido):
                duvidas.append(f"{nome_marcador}:frase_de_conteudo")
            removidos.append(removido)
            t = normalizar_espacos(t[:corte])
            houve_sufixo = True
        elif motivos_sufixo:
            duvidas.extend(motivos_sufixo)

    # B5) inline ---------------------------------------------------------------
    t_inline, removidos_inline, motivos_inline, duvida_inline = \
        aplicar_inline(t)
    if removidos_inline:
        removidos.extend(removidos_inline)
        t = t_inline
        houve_inline = True
    if duvida_inline:
        duvidas.extend(motivos_inline)

    # B6) galeria inline ("N de M" + legendas Getty repetidas) -----------------
    t_gal, removido_gal, duvida_gal, motivo_gal = remover_galeria(t)
    if duvida_gal:
        duvidas.append(motivo_gal or "galeria_protegida")
    elif removido_gal:
        removidos.append(removido_gal)
        t = t_gal
        houve_inline = True

    # Nunca truncar para menos de 30 palavras: mantem a linha e sinaliza.
    depois = contar_palavras(t)
    if removidos and depois < MIN_PALAVRAS_APOS_TRUNCAR:
        return Resultado(
            texto=texto, operacao="nenhuma", removido=" || ".join(removidos),
            antes=antes, depois=antes, duvida=True,
            duvida_motivos=duvidas + [
                f"corte_revertido_restariam_{depois}_palavras"
            ],
        )

    if not removidos and not duvidas:
        return Resultado(texto=t, operacao="nenhuma", antes=antes,
                         depois=depois)

    if removidos:
        if houve_sufixo and houve_inline:
            operacao = "sufixo+inline"
        elif houve_sufixo:
            operacao = "sufixo"
        else:
            operacao = "inline"
    else:
        operacao = "nenhuma"

    return Resultado(
        texto=t, operacao=operacao, removido=" || ".join(removidos),
        antes=antes, depois=depois, duvida=bool(duvidas),
        duvida_motivos=duvidas,
    )


# ---------------------------------------------------------------------------
# Entrada/saida
# ---------------------------------------------------------------------------
def ler_documentos(caminho: Path, formato: str) -> list[tuple[str, str, str]]:
    """Retorna [(id, header_ou_vazio, texto)]."""
    if formato == "auto":
        with caminho.open(encoding="utf-8") as f:
            formato = "blocos" if any(
                id_do_header(linha.rstrip("\n")) is not None for linha in f
            ) else "linhas"

    docs: list[tuple[str, str, str]] = []
    if formato == "blocos":
        header_atual: str | None = None
        id_atual = ""
        buffer: list[str] = []
        with caminho.open(encoding="utf-8") as f:
            for linha in f:
                linha = linha.rstrip("\n")
                novo_id = id_do_header(linha)
                if novo_id is not None:
                    if header_atual is not None:
                        docs.append((id_atual, header_atual,
                                     " ".join(buffer).strip()))
                    header_atual = linha
                    id_atual = novo_id
                    buffer = []
                    continue
                if header_atual is None:
                    continue
                if linha.startswith("MARCAÇÃO:") or linha.startswith("###"):
                    continue
                if linha.strip():
                    buffer.append(linha.strip())
            if header_atual is not None:
                docs.append((id_atual, header_atual,
                             " ".join(buffer).strip()))
    else:
        with caminho.open(encoding="utf-8") as f:
            for n, linha in enumerate(f, 1):
                linha = linha.strip()
                if not linha or linha.startswith("#"):
                    continue
                docs.append((f"L{n:06d}", "", linha))
    return docs


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Passe cirurgico v2.4 (descarte/sufixo/inline)."
    )
    ap.add_argument("--entrada", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--formato", choices=["auto", "blocos", "linhas"],
                    default="auto")
    args = ap.parse_args()

    docs = ler_documentos(args.entrada, args.formato)
    contagem = {"desc": 0, "sufixo": 0, "inline": 0, "sufixo+inline": 0,
                "nenhuma": 0, "duvida": 0}
    resultados: list[tuple[str, str, Resultado]] = []

    for ident, header, texto in docs:
        r = processar_linha(texto)
        resultados.append((ident, header, r))
        contagem[r.operacao] += 1
        if r.duvida:
            contagem["duvida"] += 1

    with args.saida.open("w", encoding="utf-8") as f:
        for ident, header, r in resultados:
            if header:
                f.write(header + "\n")
            if r.operacao == "desc":
                motivo = r.duvida_motivos[0] if r.duvida_motivos else "descarte"
                f.write(f"[DESCARTADO] {motivo}\n\n")
            else:
                f.write(r.texto + "\n\n")

    with args.log.open("w", encoding="utf-8") as f:
        f.write("id\toperacao\ttrecho_removido\tpalavras_antes\t"
                "palavras_depois\tduvida\n")
        for ident, _header, r in resultados:
            removido = r.removido.replace("\t", " ").replace("\n", "\\n")
            if r.duvida:
                motivos = ";".join(r.duvida_motivos) or "sem_motivo"
                duvida = f"sim:{motivos}"
            else:
                duvida = ""
            f.write(f"{ident}\t{r.operacao}\t{removido}\t{r.antes}\t"
                    f"{r.depois}\t{duvida}\n")

    print(f"versao={VERSAO} docs={len(docs)} "
          f"desc={contagem['desc']} sufixo={contagem['sufixo']} "
          f"inline={contagem['inline']} "
          f"sufixo+inline={contagem['sufixo+inline']} "
          f"nenhuma={contagem['nenhuma']} duvida={contagem['duvida']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
