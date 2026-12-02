"""Formata o corpus acentuado sem alterar o estilo do texto.

Pipeline: limpo/ -> acentuado/ -> (este script) corpus formatado.

Decisão de estilo: o corpus permanece minúsculo, exceto nomes próprios da
lore. Por isso não existe etapa de capitalização de início de frase.

Uso:
    python3 scripts/normalizacao/formatar_corpus.py
    python3 scripts/normalizacao/formatar_corpus.py --saida /tmp/copia.txt
"""

import argparse
import re
from pathlib import Path

ENTRADA = Path("dados/embeddings/acentuado/corpus_natacha_acentuado.txt")
SAIDA = Path("dados/embeddings/acentuado/corpus_natacha_acentuado.txt")
RELATORIO = Path("dados/embeddings/acentuado/relatorio_formatacao.txt")

# Chave buscada -> forma canônica. Nomes próprios ficam capitalizados;
# o resto do corpus continua minúsculo.
DICIONARIO_LORE = {
    "natacha": "Natacha",
    "felix": "Félix",
    "félix": "Félix",
    "rodrigo": "Rodrigo",
    "dostoievski": "Dostoiévski",
    "dostoiévski": "Dostoiévski",
    "c++": "C++",
    "event bus": "Event Bus",
    "cpu": "CPU",
    "gpu": "GPU",
    "ram": "RAM",
    "json": "JSON",
    "arca": "ARCA",
    "sentinel": "Sentinel",
    "editecc": "EditeCC",
    "analytics": "Analytics",
    "tio gemini": "Tio Gemini",
    "tio claude": "Tio Claude",
    "tio gpt": "Tio GPT",
    "tio kimi": "Tio Kimi",
}

# Só estes prefixos são tratados como fala. Sem isso, qualquer linha
# narrativa com dois-pontos vira diálogo por engano.
FALANTES = {
    "usuário",
    "usuario",
    "natacha",
    "felix",
    "rodrigo",
    "tio gemini",
    "tio claude",
    "tio gpt",
    "tio kimi",
    "bloco a",
    "bloco b",
}

# URLs, reticências, nomes de arquivo e números decimais/horários não
# devem ser tocados pela correção de espaços.
PROTEGIDO = re.compile(
    r"https?://\S+"
    r"|\.{3,}"
    r"|\b[\w-]+\.(?:js|mjs|cjs|ts|tsx|jsx|txt|cpp|hpp|cc|h|c|py|md|json|"
    r"html|css|rs|sh|bin|log|yml|yaml|toml|xml|csv|pdf|png|jpg|jpeg|gif|svg)\b"
    r"|\d+[.,:]\d+"
)


def corrigir_espacos(texto: str) -> str:
    guardados = []

    def guardar(match):
        guardados.append(match.group(0))
        return f"\x00{len(guardados) - 1}\x00"

    texto = PROTEGIDO.sub(guardar, texto)

    # Horários com espaço em volta do dois-pontos: 10 : 30 -> 10:30
    texto = re.sub(r"(\d)\s*:\s*(\d)", r"\1:\2", texto)
    # Remove espaço antes de pontuação
    texto = re.sub(r"\s+([.,;:!?])", r"\1", texto)
    # Adiciona espaço depois de pontuação, exceto antes de dígito
    texto = re.sub(r"([.,;:!?])(?=[^\s\d])", r"\1 ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    return re.sub(r"\x00(\d+)\x00", lambda m: guardados[int(m.group(1))], texto)


def formatar_dialogo(texto: str) -> str:
    match = re.match(r"^([^:]{1,40}):\s*", texto)
    if match and match.group(1).strip().lower() in FALANTES:
        nome = match.group(1).strip()
        resto = texto[match.end():]
        return f"{nome}: {resto}".rstrip()

    # Travessão de fala exige espaço depois do traço, para não estragar "---".
    if re.match(r"^[—–-]\s+", texto):
        resto = texto[1:].strip()
        return f"— {resto}".rstrip() if resto else "—"

    return texto


def capitalizar_nomes(texto: str) -> str:
    # (?<![\w.]) e (?!\w) evitam casar "ram" dentro de "programa" e
    # "json" dentro de "word2vec_v39.json".
    for chave, valor in DICIONARIO_LORE.items():
        padrao = r"(?<![\w.])" + re.escape(chave) + r"(?!\w)"
        texto = re.sub(padrao, valor, texto, flags=re.IGNORECASE)
    return texto


def processar_linha(linha: str) -> str:
    linha = linha.strip()
    if not linha:
        return ""
    linha = corrigir_espacos(linha)
    linha = formatar_dialogo(linha)
    linha = capitalizar_nomes(linha)
    return linha.strip()


def rodar_testes() -> None:
    print("Rodando testes de validação...")
    casos = [
        ("natacha: oi tudo bem", "Natacha: oi tudo bem"),
        ("tio gemini: olha isso", "Tio Gemini: olha isso"),
        ("eu fiz em c++ e event bus", "eu fiz em C++ e Event Bus"),
        ("a cpu e a ram estao ok", "a CPU e a RAM estao ok"),
        ("sao 10:30 e o valor e 1.5", "sao 10:30 e o valor e 1.5"),
        ("rodrigo . felix", "Rodrigo. Félix"),
        ("— nao me amola", "— nao me amola"),
        ("meu programa usa ram", "meu programa usa RAM"),
        ("---", "---"),
        ("o editecc usa next.js no frontend", "o EditeCC usa next.js no frontend"),
        ("cada token no corpus.txt amplia", "cada token no corpus.txt amplia"),
        ("dostoievski no porão", "Dostoiévski no porão"),
        ("usuário: oi", "usuário: oi"),
        ("felix: oi", "Félix: oi"),
        ("tio gpt: oi", "Tio GPT: oi"),
        ("bloco a: assercoes curtas", "bloco a: assercoes curtas"),
        (
            "natacha abriu grande sertao: veredas",
            "Natacha abriu grande sertao: veredas",
        ),
        (
            "a memoria de natacha e dividida em tres niveis: a cache",
            "a memoria de Natacha e dividida em tres niveis: a cache",
        ),
        (
            "arca e projeto. sentinel protege. editecc edita. analytics analisa.",
            "ARCA e projeto. Sentinel protege. EditeCC edita. Analytics analisa.",
        ),
        ("o arcabouco do arca", "o arcabouco do ARCA"),
        ("natacha escala até virar llm", "Natacha escala até virar llm"),
        ("https://exemplo.com/x", "https://exemplo.com/x"),
        ("word2vec_v39.json", "word2vec_v39.json"),
        ("salvo em json", "salvo em JSON"),
        ("10 : 30", "10:30"),
        ("", ""),
    ]
    for entrada, esperado in casos:
        resultado = processar_linha(entrada)
        if resultado != esperado:
            raise SystemExit(
                f"FALHA: {entrada!r} virou {resultado!r}, esperava {esperado!r}"
            )
    print("✅ Todos os testes passaram!")


def processar_corpus(entrada: Path, saida: Path, relatorio: Path) -> None:
    rodar_testes()
    print(f"Lendo arquivo: {entrada}...")
    linhas = entrada.read_text(encoding="utf-8").splitlines()

    formatadas = []
    mudancas = []

    for numero, linha in enumerate(linhas, start=1):
        original = linha.strip()
        # Preserva linhas vazias para que entrada e saída tenham o mesmo wc -l.
        if not original:
            formatadas.append("")
            continue

        nova = processar_linha(original)
        if nova != original:
            mudancas.append(
                f"LINHA {numero}\nANTES: {original}\nDEPOIS: {nova}\n"
            )
        formatadas.append(nova)

    if saida.resolve() == entrada.resolve():
        temporario = saida.with_name(saida.name + ".tmp")
        temporario.write_text("\n".join(formatadas) + "\n", encoding="utf-8")
        temporario.replace(saida)
    else:
        saida.parent.mkdir(parents=True, exist_ok=True)
        saida.write_text("\n".join(formatadas) + "\n", encoding="utf-8")

    relatorio.parent.mkdir(parents=True, exist_ok=True)
    relatorio.write_text("\n".join(mudancas), encoding="utf-8")

    print("-" * 50)
    print(f"Linhas: {len(formatadas)} | alteradas: {len(mudancas)}")
    print(f"Saída: {saida}")
    print(f"Relatório: {relatorio}")
    print("-" * 50)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", type=Path, default=ENTRADA)
    parser.add_argument("--saida", type=Path, default=SAIDA)
    parser.add_argument("--relatorio", type=Path, default=RELATORIO)
    args = parser.parse_args()
    processar_corpus(args.entrada, args.saida, args.relatorio)


if __name__ == "__main__":
    main()
