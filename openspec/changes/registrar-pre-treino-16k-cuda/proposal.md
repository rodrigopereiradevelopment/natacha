# Proposta de Mudança — registrar-pre-treino-16k-cuda

## Why

O estado real do projeto avançou além da Fase 6: a **Fase 7 está em andamento**
com um pré-treino de escala maior (`16k / 512d / 8L`, ~41,9M parâmetros) em
CUDA, corpus mix de ~1,5B tokens pretokenizado em 23 shards uint16, data
parallel em 1 ou 2 GPUs e retomada oficial no Kaggle a partir de 260M rumo a
400M, com marcos de 270M–400M no Hugging Face. A documentação ainda descrevia
a Fase 7 como "Planejada", o piloto do Kaggle como "Preparado, não executado",
CUDA como "Pesquisa futura" e marcos de 25M/50M.

Sem registrar o novo estado e os números medidos, os documentos passam a contar
uma história diferente do código e dos experimentos reais.

## What Changes

- Registrar a **Fase 7 em andamento** (não concluída) e separar velocidade de
  qualidade: ainda não há conclusão de qualidade de geração.
- Registrar o **BPE 16k**: `vocab_16k.json` (16.000 tokens), especiais
  `<|unk|>=0`, `<|bos|>=1`, `<|eos|>=2`, `<|pad|>=3`, `<|user|>=4`,
  `<|assistant|>=5`, paridade C++ ↔ SentencePiece de 99,998% e NFKC próprio.
- Registrar o **corpus mix de ~1,5B tokens** (3.964.434 linhas, 846.377.277
  palavras; Carolina 55% + Madras1 45%), o holdout congelado de 1,8 MB e os
  **23 shards uint16** (1.507.557.666 tokens, 4.139.239 linhas, 2,9 GB) com
  manifesto e `vocab_sha256` validado pelo trainer.
- Registrar o **trainer v2 CUDA** (`src/treino/main_train_cuda_v2.cu`):
  float32/cuBLAS, gates P2–P9 (`--gates-only`, P8 com piso float32 `1e-3`),
  avaliação holdout na GPU (`--eval-only`, fallback `--eval-cpu`), data parallel
  2 GPUs (`--gpus 2`, batch global 8, sem alterar gates), retomada por
  `estado.json` com campo `gpus` (bit-a-bit em 1 GPU) e checkpoints NATC v1 de
  `335.059.080` bytes com rotação `--keep 3`.
- Registrar os **tempos medidos** por bloco de 10M tokens: 1 GPU ~36 min
  (240M→250M em 2.128 s; 250M→260M ~36 min); 2 GPUs 260M→270M <20 min e
  270M→280M 19 min; ganho de velocidade ~1,8x (teste isolado 1,75x–1,85x;
  qualidade não validada). Registrar o custo de partida do primeiro bloco 2 GPUs
  (~40–43 min) e a projeção de cota — não medição — (~4h para os 120M
  restantes, sem partidas/quedas; cota Kaggle 30h/semana).
- Registrar explicitamente o que **ainda está pendente**: loss do bloco
  270M–280M, holdout de 270M e 280M com `--eval-only` e qualquer conclusão
  sobre qualidade de geração.
- Registrar a retomada oficial no Kaggle a partir de
  `ckpt_tok000260001328.bin` + `estado.json` (260M), `MAX_TOKENS=400000000`,
  `GPUS=1|2`, `STATE` explícito e marcos 270M–400M no Hugging Face.
- Atualizar `README.md`, `docs/STATUS.md`, `docs/visao/roadmap.md`,
  `docs/LEIGOS.md`, `docs/README.md`, `docs/arquitetura/componentes.md`,
  `docs/arquitetura/experimentos.md`, `docs/arquitetura/tokenizer.md`,
  `docs/arquitetura/pretreino_16k_shards.md`, `docs/arquitetura/treino_1b_kaggle.md`
  (nota de legado), `docs/visao/glossario.md`, `docs/DIAGRAMAS.md`,
  `docs/requisitos/requisitos-futuro.md`, `AGENTS.md` e `CLAUDE.md`.
- **Não alterar** código-fonte, headers, build ou scripts (`.cpp`, `.h`, `.cu`,
  `CMakeLists.txt`, `scripts/`).

## Capabilities

### New Capabilities

Nenhuma. Mudança exclusivamente documental; `.openspec.yaml` declara
`skip_specs: true`.

### Modified Capabilities

Nenhuma. O comportamento do treino e do chat não muda; apenas o registro
documental do estado atual e dos números medidos.

## Impact

- Documentos `.md` listados acima e artefatos OpenSpec deste change
  (`proposal.md`, `design.md`, `tasks.md`, `.openspec.yaml`).
- Nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou script alterado.
- Nenhum `git add`/`git commit` nesta etapa; o usuário revisa e commita a
  documentação separadamente.
