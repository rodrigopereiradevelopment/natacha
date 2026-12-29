# Proposta de Mudança — registrar-resultados-pretreino-16k-400m

## Why

A sessão de retomada do pré-treino 16k no Kaggle terminou e gerou o log bruto
`log360_400.txt` (não versionado): o treino rodou de 260M a 400M em 2 GPUs,
gerou o checkpoint de 400M e `final.bin`, e registrou a loss de treino. A
documentação ainda descrevia o treino como "em andamento rumo a 400M", a cota
como projeção e a loss do bloco 270M–280M como pendente.

Sem esta atualização, os documentos canônicos não refletem o resultado real da
sessão nem deixam claro que a qualidade de geração continua não validada.

## What Changes

- Registrar a sessão completa **260M→400M** em `--gpus 2`: 140.001.082 tokens em
  17.260 s (~4h47m40s; ~20,5 min/10M em média; ~8.111 tokens/s), sem quedas ou
  reinícios no log; all-reduce P2P avg 35,8 ms (max 36,3 ms) em 47.863 passos.
- Registrar os artefatos: `ckpt_tok000400002410.bin`, `final.bin`, rotação
  local com 380M/390M/400M e marcos 270M–400M no Hugging Face.
- Registrar a **loss de treino por lote** (`batch=8`) do log: bloco 270M–280M
  com média ~6,656 (faixa 6,621–6,673; último lote 6,673); bloco 260M–270M
  ~6,601; marcos 270M 6,621, 280M 6,673, 300M 6,676, 350M 6,660, 400M 6,656;
  sem melhora sustentada.
- Manter explícito que **qualidade não foi validada**: o holdout de
  270M/280M/400M com `--eval-only` ainda não foi medido e as amostras de
  geração do fim do log continuam incoerentes.
- Substituir a linguagem de "projeção de ~4h" pela medição da sessão completa
  (17.260 s de treino), mantendo a cota de 30h/semana do Kaggle.
- Atualizar `README.md`, `docs/STATUS.md`, `docs/LEIGOS.md`, `docs/README.md`,
  `docs/arquitetura/componentes.md`, `docs/arquitetura/experimentos.md`,
  `docs/arquitetura/pretreino_16k_shards.md`, `docs/visao/roadmap.md`,
  `docs/visao/glossario.md`, `docs/DIAGRAMAS.md`,
  `docs/requisitos/requisitos-futuro.md`, `AGENTS.md` e `CLAUDE.md`.
- **Não alterar** código-fonte, headers, build ou scripts.

## Capabilities

### New Capabilities

Nenhuma. Mudança exclusivamente documental; `.openspec.yaml` declara
`skip_specs: true`.

### Modified Capabilities

Nenhuma. O comportamento do treinador e do chat não muda.

## Impact

- Documentos `.md` listados acima e artefatos OpenSpec deste change.
- `log360_400.txt` permanece fora do Git (2,2 MB de log bruto).
- Nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou script alterado.
