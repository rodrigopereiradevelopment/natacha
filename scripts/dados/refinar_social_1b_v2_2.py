#!/usr/bin/env python3
# scripts/dados/refinar_social_1b_v2_2.py
"""Passe cirurgico v2.2 sobre linhas ja limpas: descarte, sufixo e inline.

Diferenca em relacao ao refinar_social_1b.py (v1.0):
  - decide por linha entre descarte, truncamento de sufixo e remocao inline;
  - protege marcadores que aparecem no meio de frase;
  - nunca trunca se sobrarem menos de 30 palavras (marca "duvida");
  - registra o trecho removido literal para auditoria manual.

Uso (teste em blocos):
  python3 scripts/dados/refinar_social_1b_v2_2.py \
      --entrada /tmp/opencode/revisao_40_estratificada.txt \
      --saida   /tmp/opencode/teste_v2_2_saida.txt \
      --log     /tmp/opencode/teste_v2_2_log.tsv

Uso (corpus, uma linha por documento):
  python3 scripts/dados/refinar_social_1b_v2_2.py \
      --entrada corpus.txt --saida corpus_v2_2.txt --log v2_2.tsv --formato linhas

Este script NAO tem caminho padrao para o corpus de 1B: --entrada, --saida e
--log sao obrigatorios, para evitar execucao acidental sobre o arquivo grande.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

VERSAO = "2.2"

# ---------------------------------------------------------------------------
# Limiares
# ---------------------------------------------------------------------------
MIN_PALAVRAS_APOS_TRUNCAR = 30
MIN_PALAVRAS_CATALOGO = 15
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
    ("destaque", re.compile(r"\bDestaque\b", re.IGNORECASE)),
    ("marcar_favorito", re.compile(
        r"\bMarcar como favorito\b|\bRetirar dos favoritos\b", re.IGNORECASE)),
    ("agende_visita", re.compile(r"\bAgende uma Visita!?", re.IGNORECASE)),
    ("autor_details", re.compile(r"\bAuthor Details\b", re.IGNORECASE)),
    ("sobre_nos", re.compile(r"\bSOBRE N[ÓO]S\b", re.IGNORECASE)),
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

# ---------------------------------------------------------------------------
# Estruturas
# ---------------------------------------------------------------------------
HEADER_BLOCO = re.compile(
    r"^===== ITEM (\d+) \| amostra (\d+) \| ([CML]) \| (\d+) palavras =====$"
)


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
            motivo = None
            if texto[inicio].islower() and parece_meio_de_frase(
                    texto[:inicio], texto[inicio:]):
                motivo = "marcador_no_meio_de_frase"
            saida.append((inicio, nome, m.group(0), motivo))
    return sorted(saida, key=lambda x: x[0])


def melhor_corte_sufixo(texto: str) -> tuple[int | None, str, str | None]:
    """Escolhe o primeiro marcador de sufixo valido.

    Retorna (posicao, nome_marcador, motivo_duvida).  Se o primeiro candidato
    estiver protegido ou deixar poucas palavras, retorna posicao=None.
    """
    for inicio, nome, marcador, motivo in candidatos_sufixo(texto):
        if motivo:
            return None, nome, motivo
        # O corte mantem o texto ANTES do marcador; a contagem de protecao
        # deve ser a do prefixo que sobrevive, nao a do trecho removido.
        prefixo = texto[:inicio]
        if contar_palavras(prefixo) < MIN_PALAVRAS_APOS_TRUNCAR:
            return None, nome, (
                f"restariam_{contar_palavras(prefixo)}_palavras"
            )
        return inicio, nome, None
    return None, "", None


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


def avaliar_catalogo(texto: str) -> tuple[bool, int]:
    """Simula a remocao de chrome e conta as palavras restantes."""
    t = texto
    # Prefixo de menu/contato.
    t, _, _, _ = remover_prefixo_chrome(t)
    # Sufixo (sem a protecao de 30 palavras: aqui so medimos o que sobra).
    corte, _, _ = melhor_corte_sufixo_sem_protecao(t)
    if corte is not None:
        t = t[:corte]
    # Inline.
    t, _, _, _ = aplicar_inline(t)
    return contar_palavras(t) < MIN_PALAVRAS_CATALOGO, contar_palavras(t)


def melhor_corte_sufixo_sem_protecao(texto: str) -> tuple[int | None, str, str | None]:
    for inicio, nome, _marcador, motivo in candidatos_sufixo(texto):
        if motivo:
            return None, nome, motivo
        return inicio, nome, None
    return None, "", None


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

    # A) descarte por conteudo ------------------------------------------------
    motivo_spam = detectar_spam(texto)
    if motivo_spam:
        return Resultado(
            texto="", operacao="desc", removido=texto,
            antes=antes, depois=0, duvida=False,
            duvida_motivos=[motivo_spam],
        )

    eh_catalogo, restantes = avaliar_catalogo(texto)
    if eh_catalogo:
        return Resultado(
            texto="", operacao="desc", removido=texto,
            antes=antes, depois=0, duvida=False,
            duvida_motivos=[f"catalogo_puro_restam_{restantes}_palavras"],
        )

    # B1) prefixo de menu/contato (inline, mas antes do sufixo) ---------------
    t, prefixo, duvida_prefixo, motivo_prefixo = remover_prefixo_chrome(texto)
    if duvida_prefixo:
        return Resultado(
            texto=texto, operacao="nenhuma", antes=antes, depois=antes,
            duvida=True, duvida_motivos=[motivo_prefixo or "prefixo_protegido"],
        )

    # B2) sufixo --------------------------------------------------------------
    corte, nome_marcador, motivo_sufixo = melhor_corte_sufixo(t)
    removidos: list[str] = []
    if prefixo:
        removidos.append(prefixo)
    if motivo_sufixo:
        # Se um prefixo ja foi removido, preserva essa remocao no texto.
        return Resultado(
            texto=t, operacao="inline" if prefixo else "nenhuma",
            removido=" || ".join(removidos), antes=antes,
            depois=contar_palavras(t), duvida=True,
            duvida_motivos=[f"{nome_marcador}:{motivo_sufixo}"],
        )
    if corte is not None:
        removidos.append(t[corte:])
        t = normalizar_espacos(t[:corte])

    # B3) inline --------------------------------------------------------------
    t, removidos_inline, motivos_inline, duvida_inline = aplicar_inline(t)
    removidos.extend(removidos_inline)

    if duvida_inline:
        # Mantem o texto que sobrou dos passos anteriores, mas sinaliza.
        return Resultado(
            texto=t, operacao="inline" if removidos else "nenhuma",
            removido=" || ".join(removidos), antes=antes,
            depois=contar_palavras(t), duvida=True,
            duvida_motivos=motivos_inline,
        )

    if removidos:
        operacao = "sufixo" if corte is not None and not removidos_inline else "inline"
        if corte is not None and removidos_inline:
            operacao = "sufixo+inline"
        return Resultado(
            texto=t, operacao=operacao, removido=" || ".join(removidos),
            antes=antes, depois=contar_palavras(t),
        )

    return Resultado(texto=t, operacao="nenhuma", antes=antes,
                     depois=contar_palavras(t))


# ---------------------------------------------------------------------------
# Entrada/saida
# ---------------------------------------------------------------------------
def ler_documentos(caminho: Path, formato: str) -> list[tuple[str, str, str]]:
    """Retorna [(id, header_ou_vazio, texto)]."""
    if formato == "auto":
        with caminho.open(encoding="utf-8") as f:
            formato = "blocos" if any(
                HEADER_BLOCO.match(linha.rstrip("\n")) for linha in f
            ) else "linhas"

    docs: list[tuple[str, str, str]] = []
    if formato == "blocos":
        header_atual: str | None = None
        id_atual = ""
        buffer: list[str] = []
        with caminho.open(encoding="utf-8") as f:
            for linha in f:
                linha = linha.rstrip("\n")
                h = HEADER_BLOCO.match(linha)
                if h:
                    if header_atual is not None:
                        docs.append((id_atual, header_atual,
                                     " ".join(buffer).strip()))
                    header_atual = linha
                    id_atual = f"ITEM {int(h.group(1)):02d}"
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
        description="Passe cirurgico v2.2 (descarte/sufixo/inline)."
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
