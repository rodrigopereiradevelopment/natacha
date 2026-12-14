#!/usr/bin/env python3
# scripts/dados/refinar_social_1b_v2_3.py
"""Passe cirurgico v2.3 sobre linhas ja limpas: descarte, sufixo e inline.

Mudancas da v2.2 para a v2.3:
  - descarte SO para spam/sexual/SEO/lixo; nao existe mais "catalogo puro"
    por tamanho restante;
  - catalogo/menu/lista passa a ser tratado como truncamento;
  - cabecalho de forum repetido (titulo + data) e removido por inline;
  - "Para participar dos grupos abaixo" e marcador de sufixo;
  - agregador com dois titulos de noticia corta no inicio do segundo;
  - qualquer sufixo que remova frase de conteudo marca "duvida";
  - se o corte deixar menos de 30 palavras, mantem a linha e marca "duvida".

Uso (teste em blocos):
  python3 scripts/dados/refinar_social_1b_v2_3.py \
      --entrada /tmp/opencode/revisao_40_estratificada.txt \
      --saida   /tmp/opencode/v2_3_teste40_saida.txt \
      --log     /tmp/opencode/v2_3_teste40_log.tsv

Uso (corpus, uma linha por documento):
  python3 scripts/dados/refinar_social_1b_v2_3.py \
      --entrada corpus.txt --saida corpus_v2_3.txt --log v2_3.tsv --formato linhas

Este script NAO tem caminho padrao para o corpus de 1B: --entrada, --saida e
--log sao obrigatorios, para evitar execucao acidental sobre o arquivo grande.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

VERSAO = "2.3"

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


def melhor_corte_sufixo(texto: str) -> tuple[int | None, str, list[str]]:
    """Escolhe o primeiro marcador de sufixo que preserve >= 30 palavras.

    Marcadores protegidos (no meio de frase) e marcadores que deixariam menos
    de 30 palavras sao PULADOS, nao encerram a busca: um marcador tardio pode
    preservar a prosa (caso do item 09).  Retorna
    (posicao|None, nome_marcador, motivos_descartados).
    """
    motivos: list[str] = []
    for inicio, nome, _marcador, motivo in candidatos_sufixo(texto):
        if motivo:
            motivos.append(f"{nome}:{motivo}")
            continue
        # O corte mantem o texto ANTES do marcador; a contagem de protecao
        # deve ser a do prefixo que sobrevive, nao a do trecho removido.
        prefixo = texto[:inicio]
        n_prefixo = contar_palavras(prefixo)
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
        description="Passe cirurgico v2.3 (descarte/sufixo/inline)."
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
