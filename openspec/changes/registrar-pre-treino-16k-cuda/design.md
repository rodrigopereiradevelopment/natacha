# Design — registrar-pre-treino-16k-cuda

## Context

O repositório está no commit `467c4e6` (`fix(treino): ajusta piloto Kaggle
para GPUS=1|2 e marcos 270M-400M`), com o índice GitNexus reindexado
(`analyze --index-only`) e up-to-date. O working tree tinha apenas
`dados/pretok_16k/` untracked; esta mudança altera somente documentação e
artefatos OpenSpec.

Fatos confirmados no código, nos scripts e nos commits recentes:

- `src/treino/main_train_cuda_v2.cu` é CUDA float32/cuBLAS, com `--gpus 1|2`,
  `--gates-only` (P2–P9), `--eval-only`/`--eval-cpu`, `--retomar/--state`,
  `--save-dir/--save-every/--keep` e campo `gpus` em `estado.json`.
- `f536039` alinhou o gate P8 à tolerância float32 (`1e-3`).
- `a5cd3b1` implementou data parallel 2 GPUs; `07b7e76` adicionou benchmark
  isolado; `b36913b` adicionou avaliação holdout GPU; `63161aa` congelou o
  holdout.
- `467c4e6` atualizou o piloto Kaggle para `GPUS=1|2`, `STATE` explícito e
  marcos default 270M–400M (`subir_marcos_hf.py` com ledger idempotente e loop).
- `docs/STATUS.md` ainda dizia "Piloto 250M no Kaggle (GPU) | Preparado, não
  executado" e "Fase 7 — SLM | Planejada"; `README.md`, `roadmap.md`,
  `componentes.md` e `AGENTS.md` ainda tinham 25M/50M, CUDA como pesquisa
  futura e Fase 7 planejada.

## Goals / Non-Goals

**Goals:**

- Refletir o estado real: Fase 6 concluída como pipeline; Fase 7 em andamento
  com pré-treino 16k em CUDA/Kaggle retomado de 260M rumo a 400M.
- Registrar números comparáveis (tempos por bloco de 10M, ganho ~1,8x, custo
  de partida, projeção de cota) e a configuração exata reproduzível.
- Separar explicitamente velocidade de qualidade: loss de 270M–280M e holdout
  de 270M/280M (`--eval-only`) ainda pendentes.
- Manter o escopo restrito a `.md` e OpenSpec.

**Non-Goals:**

- Não alterar código-fonte, headers, build ou scripts.
- Não treinar nem avaliar modelos nesta etapa.
- Não afirmar que a qualidade de geração melhorou.
- Não reescrever documentos históricos como se fossem status atual; aplicar
  nota de escopo/legado quando necessário.
- Não executar `git add`/`git commit`.

## Decisions

### 1. Fase 7 é "em andamento", não "concluída"

Pré-treino operacional e rodando não equivale a qualidade de diálogo. A
documentação registra o pipeline pronto e o treino em curso, mantendo a geração
incoerente como fato até que holdout e avaliação mostrem o contrário.

### 2. Números medidos com configuração exata (velocidade medida; qualidade não validada)

O experimento 2 GPUs fica reproduzível em todos os docs relevantes:

- `--gpus 2`, `--batch 8` global (4 sequências por GPU), `--dim 512 --layers 8
  --ff 2048 --max-seq 512 --heads 1`, `--lr 3e-4`, `--seed 42`;
- gates P2–P9 inalterados;
- tempos: 240M→250M ~36 min (2.128 s, linha `Epoch 1 ... 2128s`) em 1 GPU;
  250M→260M ~36 min em 1 GPU; 260M→270M <20 min em 2 GPUs; 270M→280M 19 min em
  2 GPUs;
- ganho ~1,8x, batendo com o teste isolado (1,75x–1,85x);
- custo de partida do primeiro bloco 2 GPUs: ~40–43 min (compilação `nvcc`,
  gates P2–P9, download do checkpoint e carga dos pesos), separado do ritmo por
  bloco;
- projeção de cota (não medição): 19 min/10M × 120M restantes ≈ 4h de relógio,
  sem contar partidas/quedas; cota Kaggle 30h/semana.

### 3. Qualidade pendente registrada, não mascarada

Os documentos deixam explícito que falta colar a `loss` do bloco 270M–280M e
medir o holdout de 270M e 280M com `--eval-only` para provar que o ganho de
velocidade não piorou o modelo. Até lá, há velocidade medida, não qualidade.

### 4. BPE 16k e chat

`vocab_16k.json` tem 16.000 tokens e especiais `<|unk|>=0`, `<|bos|>=1`,
`<|eos|>=2`, `<|pad|>=3`, `<|user|>=4`, `<|assistant|>=5`. O `--vocab` default
do chat continua BPE v2; o loader aceita as duas convenções e usa BPE 16k
quando apontado para `vocab_16k.json`.

### 5. Documentos históricos recebem nota

`docs/arquitetura/treino_1b_kaggle.md` descreve o fluxo legado
(`main_train_cuda`/BPE v2); recebe nota apontando para
`pretreino_16k_shards.md`. `plano_*.md` e `docs/arquivados/` permanecem
históricos.

### 6. `skip_specs: true`

Mudança só documental, sem alteração de comportamento; não se cria spec
artificial.

## Inventário de documentos atualizados

| Arquivo | O que mudou |
|---|---|
| `README.md` | Badges, estado atual, Fase 6/Fase 7, corpus mix 1,5B, shards, BPE 16k, CUDA 1\|2 GPUs, comandos, tempos medidos, qualidade pendente, cota, estrutura, tecnologias, docs |
| `docs/STATUS.md` | Fase 7 em andamento; piloto/retomada 260M→400M; trainer v2 CUDA/gates/eval/DP; desempenho medido; pendências de qualidade; Fases 8–10 ajustadas |
| `docs/visao/roadmap.md` | v3.3; Fase 7 em andamento; Fase 8+ com CUDA/DP antecipados; estado atual, calendário e histórico atualizados |
| `docs/LEIGOS.md` | v1.1; explicação leiga da Fase 7 (corpus grande, shards, GPU/Kaggle, checkpoints, ganho 2 GPUs e ressalva de qualidade) |
| `docs/README.md` | Índice com `pretreino_16k_shards.md`, `treino_1b_kaggle.md` (legado), tokenizer BPE v2/16k e versões |
| `docs/arquitetura/componentes.md` | v2.3; Fase 7 em andamento; stack CUDA/Kaggle/HF; persistência 16k; nova seção 7.4 do trainer v2; árvore e roadmap técnico |
| `docs/arquitetura/experimentos.md` | Nova seção de pré-treino 16k/CUDA com corpus, shards, config, tempos medidos, custo de partida, cota e qualidade pendente |
| `docs/arquitetura/tokenizer.md` | Seção BPE 16k (artefatos, especiais, uso, NFKC e paridade 99,998%) |
| `docs/arquitetura/pretreino_16k_shards.md` | Seção de ganho de velocidade medido (qualidade não validada), config exata, custo de partida, projeção de cota, qualidade pendente e retomada oficial de 260M |
| `docs/arquitetura/treino_1b_kaggle.md` | Nota de documento histórico/legado apontando para o fluxo atual |
| `docs/visao/glossario.md` | v2.2; termos Data Parallel, Checkpoint NATC v1, BPE 16k, Shards uint16; Transformer, SLM, Corpus, Tokenizer e CUDA atualizados; índice |
| `docs/DIAGRAMAS.md` | Nota de escopo incluindo Fase 7/pré-treino 16k |
| `docs/requisitos/requisitos-futuro.md` | Status da Fase 7 para em andamento e nota de CUDA/DP antecipados na Fase 8+ |
| `AGENTS.md` | Estrutura, comandos de gates/eval/HF/Kaggle, estado da Fase 7, DP 2 GPUs, tempos, qualidade pendente e cota |
| `CLAUDE.md` | Estrutura, estado da Fase 7, BPE 16k no chat, trainer CUDA/DP, tempos, qualidade pendente e cota |

## Risks / Trade-offs

- **Números de qualidade ausentes** → registrados como pendentes; nenhum doc
  declara melhoria de qualidade.
- **Confusão entre fluxo legado 1B e fluxo atual 16k** → nota explícita em
  `treino_1b_kaggle.md` e referência cruzada para `pretreino_16k_shards.md`.
- **Docs históricos lidos como status** → notas de data/escopo apontando para
  `STATUS.md`.
- **Escopo indevido** → validar `git status --short` e recusar alterações em
  `.cpp`, `.h`, `.cu`, `CMakeLists.txt`, `scripts/`.
- **Change sem spec** → `skip_specs: true` é intencional; `openspec validate`
  deve aceitar.

## Migration Plan

1. Aplicar as edições documentais.
2. Rodar `git diff --check`, checar cercas de código e conferir `git status`.
3. Rodar `openspec validate registrar-pre-treino-16k-cuda`.
4. Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e
   confirmar que só há documentação.
5. Revisar o diff; o commit fica para o usuário.

## Open Questions

- Colar a `loss` do bloco 270M–280M e medir o holdout de 270M/280M com
  `--eval-only` assim que disponíveis.
- Definir se o próximo doc de experimentos também registrará a evolução dos
  marcos 290M–400M à medida que forem concluídos.
