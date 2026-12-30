# Design — registrar-holdout-pretreino-16k

## Context

Os changes anteriores registraram o pré-treino 16k em CUDA/Kaggle até 400M e a
loss de treino do log `log360_400.txt`, mas o holdout seguia pendente. O
usuário forneceu a saída completa de quatro execuções de `--eval-only` em 2 GPUs
Tesla T4 (`modo de avaliação: GPU (GPUs usadas: 2)`) sobre
`dados/corpus_mix/mix_holdout.txt`.

Fatos das saídas:

- 1.370 sequências válidas de 1.370 linhas; 517.757 tokens avaliados em todos os
  quatro checkpoints.
- `ckpt_tok000260001328.bin` (260M): loss/token 7,13472; ppl 1254,79;
  loss/sequência 7,11442.
- `ckpt_tok000270002149.bin` (270M): 7,06134; 1166; 7,04187.
- `ckpt_tok000280000570.bin` (280M): 7,01155; 1109,37; 6,99173.
- `ckpt_tok000400002410.bin` (400M): 6,84047; 934,927; 6,82166.
- Variação 260M→400M: loss/token −0,29425 (~4,1%); ppl −25,5%.
- Config carregada em todos: `vocab=16000 dim=512 layers=8 max_seq=512`.

## Goals / Non-Goals

**Goals:**

- Registrar a tabela de holdout 260M/270M/280M/400M com data, comando, 2 GPUs,
  número de sequências e tokens.
- Registrar a leitura honesta: melhora monotônica, mas perdas absolutas ainda
  altas (ppl ~935 em 400M) e geração ainda incoerente.
- Diferenciar claramente loss de treino por lote (`batch=8`) de holdout.
- Manter o escopo restrito a `.md` e OpenSpec.

**Non-Goals:**

- Não alterar código-fonte, headers, build ou scripts.
- Não rodar treino ou avaliação (não há GPU/checkpoints neste ambiente).
- Não declarar qualidade de diálogo alcançada.
- Não versionar `log360_400.txt` nem `dados/pretok_16k/`.

## Decisions

### 1. Holdout é a evidência de generalização; treino é evidência fraca

Os números de treino por lote (~6,6–6,68) continuam registrados como loss de
treino (`batch=8`), sem melhora sustentada. O holdout (`--eval-only`) é
registrado separadamente (7,13472 → 6,84047), mostrando que a métrica de
validação melhorou monotonicamente no intervalo, apesar do ruído no loss de
treino.

### 2. Qualidade de geração permanece inconclusiva

O holdout melhora, mas a perplexidade de 934,927 em 400M ainda é alta e as
amostras de geração do fim do log continuam incoerentes. Os documentos mantêm
"qualidade de diálogo não concluída" e não prometem conversa coerente.

### 3. Versões documentais

`ROADMAP.md` → v3.5 (novo histórico 3.5), `ARQUITETURA`/`componentes.md` → v2.5,
`GLOSSARIO.md` → v2.4, `LEIGOS.md` → v1.3, com referências cruzadas ajustadas
em `docs/README.md` e cabeçalhos.

### 4. `skip_specs: true`

Mudança exclusivamente documental, sem alteração de comportamento.

## Inventário de documentos atualizados

| Arquivo | O que mudou |
|---|---|
| `README.md` | Trabalho atual, Fase 7, tabela de holdout, velocidade, objetivo imediato e tabela de fases |
| `docs/STATUS.md` | Fase 7, piloto, desempenho, tabela de holdout e remoção de "holdout pendente" |
| `docs/arquitetura/experimentos.md` | Tabela de holdout, leitura, distinção treino vs. holdout |
| `docs/arquitetura/pretreino_16k_shards.md` | Holdout medido, estado atual até 400M e geração incoerente |
| `docs/arquitetura/componentes.md` | v2.5; Fase 7, seção 7.4 e tabela de fases com holdout |
| `docs/visao/roadmap.md` | v3.5; checklist, em andamento, próximo passo, histórico 3.5 |
| `docs/visao/glossario.md` | v2.4; Data Parallel e SLM com holdout medido |
| `docs/LEIGOS.md` | v1.3; explicação leiga do holdout (erro 7,13 → 6,84; perplexidade 1255 → 935) |
| `docs/README.md` | Versões de roadmap, glossário e componentes |
| `docs/DIAGRAMAS.md` | Nota de escopo com holdout medido e geração incoerente |
| `docs/requisitos/requisitos-futuro.md` | Status da Fase 7 com holdout medido |
| `AGENTS.md` | Estado da Fase 7, holdout medido e geração incoerente |
| `CLAUDE.md` | Estado da Fase 7, holdout medido e geração incoerente |

## Risks / Trade-offs

- **Confundir loss de treino com holdout** → rótulos explícitos: treino por
  lote (`batch=8`) e holdout (`--eval-only`, 1.370 seqs / 517.757 tokens).
- **Exagerar a melhora** → registrar também os valores absolutos altos
  (ppl ~935 em 400M) e a geração incoerente.
- **Escopo indevido** → validar `git status --short` e recusar alterações em
  `.cpp`, `.h`, `.cu`, `CMakeLists.txt`, `scripts/`.

## Migration Plan

1. Aplicar as edições documentais e criar este change.
2. Rodar `git diff --check`, checar cercas de código e conferir `git status`.
3. Rodar `openspec validate registrar-holdout-pretreino-16k`.
4. Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e
   confirmar que só há documentação.
5. Commitar a documentação e reindexar o GitNexus.
