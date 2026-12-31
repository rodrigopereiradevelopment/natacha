# Design — registrar-decisao-pretreino-400m

## Context

O holdout de 260M/270M/280M/400M e a geração incoerente do 400M já estão
registrados. Faltava a decisão de pré-treino do marco 400M, consolidada em
observações do Gemini e do Claude. O Claude apontou correções necessárias
antes de registrar:

1. 300M/350M vêm de `avaliacao_holdout.tsv` (registro histórico), não da
   mesma auditoria de 400M; é preciso marcar origem e confirmar/ressalvar
   pareamento de `mix_holdout.txt`, vocabulário e caminho GPU.
2. A nota de rodapé do salto 280M→400M (`-0,17108`) está aritmeticamente
   consistente com a soma dos três intervalos; explicitar a soma.
3. A coluna `/100M` é normalização proporcional, não taxa medida diretamente.
4. Manter os limiares como provisórios.

O Gemini pediu ainda registrar `sha256` de `vocab_16k.json`, `max_tokens`,
`seed`, `temp` e `top_k` de cada rodada de geração.

## Verificações feitas

- `sha256sum dados/embeddings/bpe_16k/vocab_16k.json` =
  `53f9bb122f209ff02bf246a4201f7ca40ffd760dcca5a9ee37151bbe88721b3c`,
  coerente com `dados/embeddings/bpe_16k/sha256.txt` e com
  `vocab_sha256` de `dados/pretok_16k/shards_manifest.json`.
- `avaliacao_holdout.tsv` não foi encontrado no repositório nem em
  `/home/rodrigo`; o pareamento de 300M/350M não pôde ser confirmado.
- Parâmetros de geração no código (`src/treino/main_train_cuda_v2.cu`):
  `model.generate(ids, 50)` com `temp = 0.8f`, `std::mt19937 rng(42)` e sem
  top-k (softmax sobre o vocabulário completo), interrompendo em EOS. O
  trainer não expõe flags de geração nessa chamada; esses são os valores
  fixos do código.
- Contas conferidas:
  - 260M→400M: `6,84047 - 7,13472 = -0,29425` (140M tokens) ≈ `-0,210/100M`;
  - 280M→400M: `6,84047 - 7,01155 = -0,17108` (120M tokens) ≈ `-0,143/100M`;
  - 280M→300M + 300M→350M + 350M→400M =
    `-0,04055 - 0,081 - 0,04953 = -0,17108`;
  - 350M→400M: `-0,04953` (50M tokens) ≈ `-0,099/100M`.

## Goals / Non-Goals

**Goals:**

- Registrar a decisão de pré-treino do 400M com origem, lacunas e ressalvas
  explícitas.
- Separar auditoria pareada (260M/270M/280M/400M) de histórico não pareado
  (300M/350M).
- Rotular `/100M` como normalização proporcional e manter limiares provisórios.
- Registrar parâmetros da rodada de geração e hipóteses em aberto.
- Manter o escopo restrito a `.md` e OpenSpec.

**Non-Goals:**

- Não alterar código-fonte, headers, build ou scripts.
- Não rodar treino, geração ou avaliação (não há GPU/checkpoints neste
  ambiente).
- Não declarar qualidade de diálogo alcançada nem decidir corte definitivo.
- Não versionar `log360_400.txt` nem `dados/pretok_16k/`.

## Decisions

### 1. Seção única em `docs/arquitetura/experimentos.md`

A decisão completa fica no log de experimentos; `README.md` e
`pretreino_16k_shards.md` resumem e apontam para ela, evitando duplicar a
tabela e as ressalvas.

### 2. 300M/350M como histórico não pareado

Como `avaliacao_holdout.tsv` não existe no repositório/ambiente e não há
evidência de mesmo holdout/vocab/GPU, as linhas de 300M/350M ficam marcadas
como “Histórico (`avaliacao_holdout.tsv`; não pareado)” e não entram na série
de auditoria. A tabela mantém a coluna de origem, as lacunas e a nota do salto
direto 280M→400M.

### 3. `/100M` como normalização proporcional

O cabeçalho da coluna e as notas deixam explícito que `/100M` é conversão
proporcional do delta bruto pelo tamanho do intervalo, não medição direta.
Também registra a referência total 260M→400M (`-0,210/100M`) e a do salto
280M→400M (`-0,143/100M`).

### 4. Limiares provisórios

Os valores `<= -0,04` por 50M–100M tokens, `< ~0,015` por 100M e a redução da
fração não-ASCII/lixo ficam marcados como provisórios, a calibrar com série
uniforme e pareada; não são conclusão nem decisão fechada de corte.

### 5. Parâmetros de geração registrados

Registra-se o SHA-256 do vocab e os parâmetros do gerador do trainer
(`max_tokens=50`, `seed=42`, `temp=0,8`, `top_k` ausente/ilimitado), deixando
claro que são valores fixos do código, não flags de CLI daquela chamada.

## Inventário de documentos atualizados

| Arquivo | O que mudou |
|---|---|
| `docs/arquitetura/experimentos.md` | Nova seção “Decisão de Pré-Treino — Natacha (Marco 400M)” com tabela, notas, geração, hipóteses e critério provisório |
| `README.md` | Parágrafo resumindo pareamento, histórico não pareado e critério provisório, com ponteiro |
| `docs/arquitetura/pretreino_16k_shards.md` | Ressalva de pareamento de 300M/350M e ponteiro para o critério em `experimentos.md` |

## Risks / Trade-offs

- **Misturar fontes** → coluna de origem e ressalva explícita para 300M/350M.
- **Ler `/100M` como medição direta** → rótulo “normalização proporcional” e
  nota com os intervalos reais.
- **Tratar limiares como definitivos** → texto marca “provisórios, a calibrar”
  e exige série pareada.
- **Registrar parâmetros não observados na execução** → indicar que `seed`,
  `temp` e `top_k` são os fixos do código do trainer, com a ressalva de que não
  houve flags de CLI de geração na chamada.

## Migration Plan

1. Aplicar as edições documentais e criar este change.
2. Rodar `git diff --check`, checar cercas de código e conferir `git status`.
3. Rodar `openspec validate registrar-decisao-pretreino-400m`.
4. Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e
   confirmar que só há documentação.
5. Commitar a documentação e reindexar o GitNexus.
