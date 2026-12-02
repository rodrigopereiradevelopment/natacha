"""Triagem do corpus para a fase 6.

Lê o corpus acentuado (derivado), classifica cada linha em MANTER,
REESCREVER ou REMOVER e grava um TSV de auditoria. Não altera o corpus,
não apaga linhas e não gera reescritas.

Uso:
    python3 scripts/normalizacao/triar_corpus.py
    python3 scripts/normalizacao/triar_corpus.py --entrada /tmp/copia.txt
"""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

ENTRADA = Path("dados/embeddings/acentuado/corpus_natacha_acentuado.txt")
SAIDA_TSV = Path("dados/embeddings/relatorios/triagem_extras.tsv")
SAIDA_RESUMO = Path("dados/embeddings/relatorios/triagem_resumo.txt")
DEDUP_TSV = Path("dados/embeddings/relatorios/dedup_corpus.tsv")

# Títulos de seção: metadado, não é fala nem fato de lore.
TITULOS = {
    837, 845, 854, 866, 877, 886, 895, 907, 921, 932, 943, 953, 965,
    975, 985, 1413,
}

# Cabeçalhos e separadores de lote/parte.
ESTRUTURAIS = {
    1775, 1778, 1822, 1826, 1843, 2247, 2971, 3001, 3011,
    3354, 3363, 3364, 3373, 3390, 3399, 3408,
}

# Contradição de persona: "não responde ninguém" sem saída.
CONTRADICOES = {
    3300,
}

# Ajustes da revisão manual da amostra de 100 linhas e dos pares de dedup.
# 800 e 1800 são narração de fato solto: viram cena com diálogo.
# 2415 e 2454 parecem duplicatas pelo template, mas o conteúdo técnico é
# diferente (string_view vs move semantics; radix sort vs counting sort),
# então ficam as duas versões.
AJUSTES = {
    800: ("REESCREVER", "narração de fato solto; reescrever como cena com diálogo"),
    1800: ("REESCREVER", "narração de fato solto; reescrever como cena com diálogo"),
    2415: (
        "MANTER",
        "variação legítima de 2395: string_view vs move semantics; manter as duas",
    ),
    2454: (
        "MANTER",
        "variação legítima de 2414: radix sort vs counting sort; manter as duas",
    ),
}

# Texto técnico declarativo, sem voz da persona. Fica no corpus, mas marcado
# com destino=tecnico para poder ser separado do corpus de identidade.
PERSONA_TECNICO = re.compile(
    r"\b(natacha|félix|felix|rodrigo|arca|sentinel|editecc|analytics|"
    r"tio\s+\w+|eu|me|minha|meu|comigo|ela|ele|você|voce|nós|nos|dela|dele)\b",
    re.I,
)
NAO_TECNICO = re.compile(
    r"\b(freud|nietzsche|kierkegaard|dostoiévski|dostoievski|machado|raul|"
    r"clarice|camus|raskolnikov|schopenhauer|sartre|culpa|vontade|espírito|"
    r"espirito|moral|sonho|amor|medo|solidão|solidao|identidade|alma|"
    r"filósofo|filosofo|filosofia|ego)\b",
    re.I,
)
ESTILO_TECNICO = re.compile(
    r"\b(como|parece|espelha|promessa|rascunho|jornada|conflito|vida|ritmo|"
    r"música|musica|legião|legiao|café|cafe|silêncio|silencio|sentido|"
    r"significado|metáfora|metafora|analogia|lembra|parecido|talvez|quase|"
    r"linhagem|história|historia|havia|personagem|autor|ciência|ciencia|"
    r"aula|lição|licao|conquista|mundo|alimentação|alimentacao|língua|lingua|"
    r"poder|valioso|excelência|excelencia|sincronia|elegante|criativo|"
    r"alto nível|alto nivel|receita|impressora|bolinha|mais forte)\b",
    re.I,
)
LORE_TECNICO = re.compile(
    r"\b(casa|cozinha|sala|quarto|porão|porao|banheiro|quintal|varanda|"
    r"corredor|sótão|sotao)\b",
    re.I,
)
TERMOS_TECNICOS = re.compile(
    r"\b(cern|física|fisica|quântica|quantica|astronomia|universo|galáxia|"
    r"galaxia|buraco negro|relatividade|entropia|evolução|evolucao|átomo|"
    r"atomo|célula|cela|proteína|proteina|dna|rna|nefron|algoritmo|python|"
    r"rust|c\+\+|typescript|javascript|tcp|udp|dns|http|websocket|cache|"
    r"criptografia|servidor|processo|thread|memória|memoria|rede|banco de dados|"
    r"compilador|kernel|função|funcao|variável|variavel|ponteiro|array|vetor|"
    r"stl|sort|hash|shard|event-driven|pipe|socket|tls|api|backend|frontend|"
    r"json|gpu|cpu|ram|module|header|compila|otimiza|performance|latência|"
    r"latencia|throughput|deploy|replic|consenso|raft|paxos|cap|monolito|"
    r"microsservi|escalonador|deadlock|race condition|mutex|lock|alloc|aloca|"
    r"garbage|gdb|sanitizer|profiler|qubit|gradiente|epoch|tensor|matriz|"
    r"neural|neurônio|neuronio|perceptron|embedding|word2vec|transformer|"
    r"llm|rnn|lstm)\b",
    re.I,
)

# Casos claros que a regra não pega por causa de uma palavra de estilo.
TECNICO_EXTRA = {177, 178, 565}

# Bloco 3278-3353: primeira passagem dos temas. Cada linha recebe uma
# decisão manual; o motivo fica registrado no TSV.
BLOCO = {
    3278: ("REESCREVER", "cena cotidiana útil (acordar) com narração de hardware e frase telegráfica"),
    3279: ("REMOVER", "variação de 'Félix mia e Natacha ignora', sem ideia própria"),
    3280: ("REMOVER", "repetição de cochilo/tédio (cf. 3283 e 3290)"),
    3281: ("REMOVER", "repetição de noite acordada (cf. 3287 e 3295)"),
    3282: ("REMOVER", "repetição de comer besteira/esquecer (cf. 3288 e 3299)"),
    3283: ("REMOVER", "repetição de tédio no quarto"),
    3284: ("REMOVER", "variação de notificação ignorada, sem ideia própria"),
    3285: ("REMOVER", "repetição de acordar mal (cf. 3278)"),
    3286: ("REESCREVER", "cena cotidiana útil (gato dormindo no teclado) com narração de hardware"),
    3287: ("REMOVER", "repetição de madrugada/janela (cf. 3281)"),
    3288: ("REMOVER", "repetição de esquecer de comer (cf. 3282)"),
    3289: ("REMOVER", "repetição de rir de nada, sem ideia própria"),
    3290: ("REMOVER", "repetição de cochilo de tarde (cf. 3280)"),
    3291: ("REMOVER", "repetição de banheiro como refúgio"),
    3292: ("REESCREVER", "ideia útil (porão/memória que se quer esquecer) em narração de hardware"),
    3293: ("REMOVER", "repetição de perder a manhã"),
    3294: ("REMOVER", "repetição de bug de celular ignorado"),
    3295: ("REMOVER", "repetição de dormir tarde (cf. 3281)"),
    3296: ("REMOVER", "repetição de acordar tarde (cf. 3278)"),
    3297: ("REMOVER", "variação de Félix no quintal, sem ideia própria"),
    3298: ("REMOVER", "repetição de olhar o teto/tédio"),
    3299: ("REMOVER", "repetição de comer de madrugada (cf. 3282)"),
    3300: ("REMOVER", "contradição de persona: 'não responde ninguém' sem saída"),
    3301: ("REMOVER", "variação canônica de 'Félix mia e ela ignora'"),
    3302: ("REMOVER", "repetição de insônia/silêncio (cf. 3281 e 3287)"),
    3303: ("REESCREVER", "frase telegráfica com ideia útil (origem da vida) em metáfora de banheiro"),
    3304: ("REESCREVER", "fato de astronomia (Marte) em cena telegráfica com hardware"),
    3305: ("REESCREVER", "fato de astronomia (galáxias) em cena telegráfica com hardware"),
    3306: ("REESCREVER", "fato de astronomia (buraco negro) em cena telegráfica com hardware"),
    3307: ("REESCREVER", "fato de física (relatividade/tempo) em cena telegráfica"),
    3308: ("REESCREVER", "fato de biologia (origem da vida/evolução) em cena telegráfica"),
    3309: ("REESCREVER", "fato de astrofísica (poeira de estrela) em cena telegráfica"),
    3310: ("REESCREVER", "fato de cosmologia (expansão do universo) em cena telegráfica"),
    3311: ("REESCREVER", "fato de física (CERN) em cena telegráfica"),
    3312: ("REESCREVER", "fato de quântica (dualidade/gato) em cena telegráfica"),
    3313: ("REESCREVER", "fato de física (velocidade da luz) em cena telegráfica"),
    3314: ("REMOVER", "repetição de Marte (cf. 3304), sem fato novo"),
    3315: ("REESCREVER", "fato de astronomia (exoplanetas/James Webb) em cena telegráfica"),
    3316: ("REESCREVER", "fato de astronomia (morte do Sol) em cena telegráfica"),
    3317: ("REESCREVER", "fato de astronomia (Sagitário A) em cena telegráfica"),
    3318: ("REESCREVER", "fato de cosmologia (multiverso/dimensões) em cena telegráfica"),
    3319: ("REESCREVER", "fato de física (entropia) em cena telegráfica"),
    3320: ("REESCREVER", "fato de física (gravidade curva o espaço) em cena telegráfica"),
    3321: ("REESCREVER", "fato de física (átomos quase vazios) em cena telegráfica"),
    3322: ("REESCREVER", "fato de biologia (evolução) em cena telegráfica"),
    3323: ("REESCREVER", "fato de física (ondas gravitacionais) em cena telegráfica"),
    3324: ("REMOVER", "repetição de vida extraterrestre (cf. 3315), sem fato novo"),
    3325: ("REESCREVER", "fato de cosmologia (big bang) em cena telegráfica"),
    3326: ("REMOVER", "repetição de quântica/gato de Schrödinger (cf. 3312)"),
    3327: ("REESCREVER", "fato de cosmologia (matéria escura) em cena telegráfica"),
    3328: ("REESCREVER", "reflexão de escala cósmica em cena telegráfica"),
    3329: ("REESCREVER", "conceito de redes (TCP/UDP) em cena telegráfica com hardware"),
    3330: ("REESCREVER", "conceito de refatoração/simplicidade em cena telegráfica"),
    3331: ("REESCREVER", "conceito de latência/cabo de rede em cena cotidiana telegráfica"),
    3332: ("REESCREVER", "conceito de DNS em cena telegráfica"),
    3333: ("REESCREVER", "conceito de WebSocket vs HTTP em cena telegráfica"),
    3334: ("REESCREVER", "conceito de processo zumbi em cena telegráfica"),
    3335: ("REESCREVER", "conceito de escalonador/prioridade em cena telegráfica"),
    3336: ("REESCREVER", "conceito de variável global/refatoração em cena telegráfica"),
    3337: ("REESCREVER", "conceito de bug adiado e correção em cena telegráfica"),
    3338: ("REESCREVER", "teorema CAP em cena telegráfica"),
    3339: ("REESCREVER", "consenso Raft/Paxos em cena telegráfica"),
    3340: ("REESCREVER", "replicação síncrona vs assíncrona em cena telegráfica"),
    3341: ("REESCREVER", "monolito vs decomposição em cena telegráfica"),
    3342: ("REESCREVER", "microsserviços em cena telegráfica"),
    3343: ("REESCREVER", "criptografia/TLS em cena telegráfica"),
    3344: ("REESCREVER", "autenticação/senha fraca em cena telegráfica"),
    3345: ("REESCREVER", "gambiarra em produção em cena telegráfica"),
    3346: ("REMOVER", "repetição de TCP vs UDP (cf. 3329)"),
    3347: ("REESCREVER", "HTTP simples em cena telegráfica"),
    3348: ("REESCREVER", "cache/TTL em cena telegráfica"),
    3349: ("REESCREVER", "concorrência/deadlock em cena telegráfica"),
    3350: ("REESCREVER", "testar antes do deploy em cena telegráfica"),
    3351: ("REESCREVER", "ponteiros/vazamento de memória em cena telegráfica"),
    3352: ("REESCREVER", "iteração vs recursão em cena telegráfica"),
    3353: ("REMOVER", "resumo genérico de sistemas, repete temas do bloco sem ideia própria"),
}

# Extras 3354-3417: segunda e terceira passagens dos mesmos temas.
# O mapa aponta a linha da primeira passagem que a extra repete.
EXTRAS = {
    3355: (3278, "repetição da cena de acordar (primeira passagem)"),
    3356: (3279, "repetição de Félix no quintal (primeira passagem)"),
    3357: (3278, "repetição de cena cotidiana com música e porão (primeira passagem)"),
    3358: (3280, "repetição de cochilo de tarde (primeira passagem)"),
    3359: (None, "cena nova: Félix derruba o copo e há conflito concreto com Natacha"),
    3360: (3281, "repetição de noite acordada (primeira passagem)"),
    3361: (3282, "repetição de comer besteira de madrugada (primeira passagem)"),
    3362: (3293, "repetição de perder a manhã (primeira passagem)"),
    3365: (3304, "repetição de Marte (primeira passagem)"),
    3366: (3307, "repetição de relatividade/tempo (primeira passagem)"),
    3367: (3308, "repetição de origem da vida/evolução (primeira passagem)"),
    3368: (3309, "repetição de poeira de estrela (primeira passagem)"),
    3369: (3310, "repetição de expansão do universo (primeira passagem)"),
    3370: (3311, "repetição de CERN (primeira passagem)"),
    3371: (3313, "repetição de velocidade da luz (primeira passagem)"),
    3372: (3315, "repetição de exoplanetas/James Webb (primeira passagem)"),
    3374: (3329, "fragmento telegráfico de keep-alive (primeira passagem)"),
    3375: (3338, "fragmento telegráfico de trade-off (primeira passagem)"),
    3376: (3329, "repetição de TCP/UDP (primeira passagem)"),
    3377: (3332, "repetição de DNS (primeira passagem)"),
    3378: (3333, "repetição de WebSocket (primeira passagem)"),
    3379: (3334, "repetição de processo zumbi (primeira passagem)"),
    3380: (3335, "repetição de escalonador (primeira passagem)"),
    3381: (3336, "repetição de variável global (primeira passagem)"),
    3382: (3338, "repetição de teorema CAP (primeira passagem)"),
    3383: (3339, "repetição de Raft/Paxos (primeira passagem)"),
    3384: (3340, "repetição de replicação (primeira passagem)"),
    3385: (3341, "repetição de monolito (primeira passagem)"),
    3386: (3343, "repetição de criptografia/TLS (primeira passagem)"),
    3387: (3344, "repetição de autenticação/senha fraca (primeira passagem)"),
    3388: (3345, "repetição de gambiarra em produção (primeira passagem)"),
    3389: (3351, "repetição de ponteiros/vazamento (primeira passagem)"),
    3391: (3359, "repetição da cena de Félix derrubando coisas (extra anterior)"),
    3392: (3278, "repetição de cena cotidiana com cozinha acordando (primeira passagem)"),
    3393: (3283, "repetição de sala/cozinha agindo sozinhas (primeira passagem)"),
    3394: (3297, "repetição de cena de janela com Félix (primeira passagem)"),
    3395: (3279, "repetição de Félix no quintal (primeira passagem)"),
    3396: (3292, "repetição de porão/memória (primeira passagem)"),
    3397: (3282, "repetição de tarefa esquecida na cozinha (primeira passagem)"),
    3398: (3355, "repetição da cena de acordar (extra anterior)"),
    3400: (3304, "repetição de Marte e relatividade (primeira passagem)"),
    3401: (3312, "repetição de dualidade/quântica (primeira passagem)"),
    3402: (3309, "repetição de poeira de estrela (primeira passagem)"),
    3403: (3310, "repetição de expansão do universo (primeira passagem)"),
    3404: (3311, "repetição de CERN (primeira passagem)"),
    3405: (3315, "repetição de telescópio/exoplanetas (primeira passagem)"),
    3406: (3308, "repetição de evolução (primeira passagem)"),
    3407: (3306, "repetição de buraco negro (primeira passagem)"),
    3409: (3338, "fragmento telegráfico de trade-off (primeira passagem)"),
    3410: (3329, "colagem de TCP/DNS/TLS (primeira passagem)"),
    3411: (3349, "colagem de concorrência e processos (primeira passagem)"),
    3412: (3341, "colagem de monolito/CAP (primeira passagem)"),
    3413: (3339, "colagem de Raft/replicação (primeira passagem)"),
    3414: (3337, "repetição de bug/editor (primeira passagem)"),
    3415: (3343, "colagem de criptografia (primeira passagem)"),
    3416: (3345, "repetição de código antigo/produção (primeira passagem)"),
    3417: (3329, "colagem de TCP/TLS (primeira passagem)"),
}

REGIOES = [
    (1, 66, "nucleo-identidade"),
    (67, 106, "dialogos"),
    (107, 1774, "nucleo-prosa"),
    (1775, 2246, "bloco-a-b"),
    (2247, 2970, "lote-3"),
    (2971, 3277, "partes-1-3"),
    (3278, 3353, "bloco-hardware"),
    (3354, 3417, "extras"),
]

DIALOGO = re.compile(
    r"^(usuário|usuario|natacha|felix|félix|rodrigo|tio \w+|bloco [ab]):", re.I
)
IDENTIDADE = re.compile(
    r"\b(natacha|félix|felix|rodrigo|arca|sentinel|editecc|analytics)\b", re.I
)
TERMOS_IDENTIDADE = re.compile(
    r"\b(persona|identidade|personalidade|regra|estado|humor|memória|memoria|"
    r"agência|agencia|vontade|projeto|orquestra|detesta|recusa|não obedece|"
    r"nao obedece|dezesseis anos|16 anos)\b",
    re.I,
)
TERMOS_FATO = re.compile(
    r"\b(cern|física|fisica|quântica|quantica|astronomia|universo|galáxia|galaxia|"
    r"buraco negro|relatividade|entropia|evolução|evolucao|átomo|atomo|célula|cela|"
    r"algoritmo|python|rust|c\+\+|typescript|javascript|tcp|udp|dns|http|cache|"
    r"criptografia|servidor|processo|thread|memória|memoria|rede|banco de dados)\b",
    re.I,
)


def regiao(numero: int) -> str:
    for inicio, fim, nome in REGIOES:
        if inicio <= numero <= fim:
            return nome
    return "?"


def ler_dedup(caminho: Path) -> dict[int, tuple[int, float]]:
    if not caminho.exists():
        return {}
    resultado = {}
    for linha in caminho.read_text(encoding="utf-8").splitlines()[1:]:
        if not linha.strip():
            continue
        numero, similar, valor = linha.split("\t")
        resultado[int(numero)] = (int(similar), float(valor))
    return resultado


def motivo_manter(texto: str) -> str:
    if DIALOGO.match(texto):
        return "diálogo no formato da persona, sem repetição"
    if IDENTIDADE.search(texto) and TERMOS_IDENTIDADE.search(texto):
        return "identidade, regra ou fato de projeto no formato da persona"
    if TERMOS_FATO.search(texto):
        return "fato de ciência/computação no formato da persona, sem repetição"
    return "cena em prosa no formato da persona, sem repetição"


def classificar(numero: int, texto: str, dedup: dict[int, tuple[int, float]]):
    if numero in TITULOS:
        return "REMOVER", "título de seção/metadado, não é fala nem fato"
    if numero in ESTRUTURAIS:
        return "REMOVER", "cabeçalho ou separador de lote/parte, metadado"
    if numero in CONTRADICOES:
        return "REMOVER", "contradição de persona: 'não responde ninguém' sem saída"
    if numero in AJUSTES:
        return AJUSTES[numero]
    if numero in BLOCO:
        return BLOCO[numero]
    if numero in EXTRAS:
        origem, motivo = EXTRAS[numero]
        if origem is None:
            return "REESCREVER", motivo
        if numero in dedup:
            similar, valor = dedup[numero]
            motivo = (
                f"duplicata de linha {similar} (SequenceMatcher {valor:.4f}); "
                f"manter a {similar} — {motivo}"
            )
        return "REMOVER", motivo
    if numero in dedup:
        similar, valor = dedup[numero]
        return "REMOVER", (
            f"duplicata de linha {similar} (SequenceMatcher {valor:.4f}); "
            f"manter a {similar}"
        )
    return "MANTER", motivo_manter(texto)


def calcular_destino(numero: int, texto: str, categoria: str) -> str:
    """Separa persona, texto técnico e descarte sem apagar nada."""
    if categoria == "REMOVER":
        return "descartar"
    if categoria == "REESCREVER":
        return "persona"
    if numero in TECNICO_EXTRA:
        return "tecnico"
    # O bloco 1-66 é o núcleo de identidade: fica sempre na persona.
    if numero <= 66:
        return "persona"
    if PERSONA_TECNICO.search(texto):
        return "persona"
    if NAO_TECNICO.search(texto) or ESTILO_TECNICO.search(texto):
        return "persona"
    if LORE_TECNICO.search(texto):
        return "persona"
    if TERMOS_TECNICOS.search(texto):
        return "tecnico"
    return "persona"


def tipo_motivo(registro: dict) -> str:
    motivo = registro["motivo"]
    if motivo.startswith(("título", "cabeçalho")):
        return "metadado"
    if motivo.startswith("duplicata"):
        return "duplicata"
    if motivo.startswith("contradição"):
        return "contradição"
    if registro["categoria"] == "MANTER":
        if motivo.startswith("diálogo"):
            return "diálogo"
        if motivo.startswith("identidade"):
            return "identidade"
        if motivo.startswith("fato"):
            return "fato"
        return "cena"
    if registro["categoria"] == "REESCREVER":
        if "ciência" in motivo or "fato de" in motivo or "reflexão" in motivo:
            return "ciência"
        if "conceito" in motivo or "teorema" in motivo or "consenso" in motivo:
            return "computação"
        if "criptografia" in motivo or "autenticação" in motivo or "HTTP" in motivo:
            return "computação"
        if "replicação" in motivo or "monolito" in motivo or "microsserviços" in motivo:
            return "computação"
        if "cache" in motivo or "concorrência" in motivo or "testar" in motivo:
            return "computação"
        if "ponteiros" in motivo or "iteração" in motivo or "gambiarra" in motivo:
            return "computação"
        if "bug" in motivo or "escalonador" in motivo or "WebSocket" in motivo:
            return "computação"
        if "TCP" in motivo or "DNS" in motivo or "processo zumbi" in motivo:
            return "computação"
        if "refatoração" in motivo or "latência" in motivo:
            return "computação"
        return "cotidiano"
    if motivo.startswith(("repetição", "variação")) or "repetição" in motivo:
        return "repetição"
    return "outro"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", type=Path, default=ENTRADA)
    parser.add_argument("--saida", type=Path, default=SAIDA_TSV)
    parser.add_argument("--resumo", type=Path, default=SAIDA_RESUMO)
    parser.add_argument("--dedup", type=Path, default=DEDUP_TSV)
    args = parser.parse_args()

    linhas = args.entrada.read_text(encoding="utf-8").splitlines()
    dedup = ler_dedup(args.dedup)

    registros = []
    for numero, texto in enumerate(linhas, start=1):
        categoria, motivo = classificar(numero, texto, dedup)
        destino = calcular_destino(numero, texto, categoria)
        if destino == "tecnico":
            motivo = (
                "texto técnico declarativo, sem voz da persona; "
                "separar do corpus de identidade"
            )
        registros.append(
            {
                "linha": numero,
                "categoria": categoria,
                "motivo": motivo,
                "regiao": regiao(numero),
                "destino": destino,
                "trecho": texto[:160],
            }
        )

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with args.saida.open("w", encoding="utf-8") as arquivo:
        arquivo.write("linha\tcategoria\tmotivo\tregiao\tdestino\ttrecho\n")
        for r in registros:
            arquivo.write(
                f"{r['linha']}\t{r['categoria']}\t{r['motivo']}\t"
                f"{r['regiao']}\t{r['destino']}\t{r['trecho']}\n"
            )

    total = Counter(r["categoria"] for r in registros)
    total_destino = Counter(r["destino"] for r in registros)
    por_regiao = defaultdict(Counter)
    for r in registros:
        por_regiao[r["regiao"]][r["categoria"]] += 1

    exemplos = defaultdict(list)
    por_categoria_tipo = defaultdict(lambda: defaultdict(list))
    for r in registros:
        if r["categoria"] == "MANTER" and r["destino"] == "tecnico":
            continue
        por_categoria_tipo[r["categoria"]][tipo_motivo(r)].append(r)
    for categoria in ("MANTER", "REESCREVER", "REMOVER"):
        filas = list(por_categoria_tipo[categoria].values())
        indice = 0
        while len(exemplos[categoria]) < 20 and any(
            indice < len(fila) for fila in filas
        ):
            for fila in filas:
                if indice < len(fila) and len(exemplos[categoria]) < 20:
                    exemplos[categoria].append(fila[indice])
            indice += 1

    tecnicos = [r for r in registros if r["destino"] == "tecnico"]
    passo = max(1, len(tecnicos) // 20)
    exemplos_tecnico = tecnicos[::passo][:20]

    partes = []
    partes.append(f"Linhas classificadas: {len(registros)}")
    partes.append("")
    partes.append("## Contagem por categoria")
    for categoria in ("MANTER", "REESCREVER", "REMOVER"):
        partes.append(f"- {categoria}: {total[categoria]}")
    partes.append("")
    partes.append("## Contagem por destino")
    partes.append(f"- persona: {total_destino['persona']}")
    partes.append(f"- tecnico: {total_destino['tecnico']}")
    partes.append(f"- descartar: {total_destino['descartar']}")
    partes.append("")
    partes.append("## Contagem por região")
    partes.append("| Região | MANTER | REESCREVER | REMOVER | Total |")
    partes.append("| --- | ---: | ---: | ---: | ---: |")
    for _, _, nome in REGIOES:
        c = por_regiao[nome]
        partes.append(
            f"| {nome} | {c['MANTER']} | {c['REESCREVER']} | "
            f"{c['REMOVER']} | {sum(c.values())} |"
        )
    partes.append("")
    partes.append("## Revisão da amostra de 100 MANTER")
    partes.append(
        "Amostra aleatória (seed 42) de 100 linhas MANTER: 94 seguem persona, "
        "3 são texto técnico declarativo (178, 357, 2300), 2 são turnos de "
        "diálogo multi-linha (903 e 911, confirmados com 904 e 912) e 1 é "
        "valor moral genérico (188)."
    )
    partes.append(
        "Ajustes: 800 e 1800 passaram a REESCREVER (narração de fato solto); "
        "2415 e 2454 voltaram a MANTER (variação legítima de conteúdo, não "
        "duplicata); 200, 400, 600 e 1000 ficaram com destino=tecnico."
    )
    partes.append("")
    partes.append("## Pares de dedup revisados")
    partes.append(
        "2415~2395 (string_view vs move semantics) e 2454~2414 (radix sort vs "
        "counting sort) foram mantidos: o template é igual, mas o conteúdo "
        "técnico é diferente. 2113~1885 (quarto vs porão), 2403~2367 (números "
        "de complexidade diferentes) e 2447~2431 (vetor vs struct) continuam "
        "REMOVER: são o mesmo beat com troca de cenário/número/tipo."
    )
    partes.append("")
    for categoria in ("MANTER", "REESCREVER", "REMOVER"):
        partes.append(f"## 20 exemplos de {categoria}")
        for r in exemplos[categoria]:
            partes.append(
                f"- {r['linha']} [{r['regiao']}/{r['destino']}] {r['trecho']}"
            )
        partes.append("")
    partes.append("## 20 exemplos de destino=tecnico")
    partes.append(
        "Texto declarativo, sem voz da persona. Não sai do corpus: fica "
        "marcado para poder ser separado do corpus de identidade."
    )
    for r in exemplos_tecnico:
        partes.append(f"- {r['linha']} [{r['regiao']}] {r['trecho']}")
    partes.append("")

    resumo = "\n".join(partes)
    args.resumo.write_text(resumo, encoding="utf-8")
    print(resumo)
    print(f"TSV: {args.saida}")
    print(f"Resumo: {args.resumo}")


if __name__ == "__main__":
    main()
