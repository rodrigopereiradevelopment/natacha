# Tarefas — registrar-pre-treino-16k-cuda

## 1. Registro documental aplicado

- [x] 1.1 Atualizar `README.md` com badges, estado atual, Fase 7 em andamento, corpus mix 1,5B, shards uint16, BPE 16k, CUDA 1|2 GPUs, tempos medidos, custo de partida, cota, qualidade pendente, estrutura, tecnologias e documentos. Verificação: `grep -n 'Fase 7\|1,8x\|270M → 280M\|qualidade' README.md` retorna as ocorrências.
- [x] 1.2 Atualizar `docs/STATUS.md` com Fase 7 em andamento, piloto/retomada de 260M para 400M, trainer v2 CUDA (gates/avaliação/DP/retomada), desempenho medido e pendências de qualidade. Verificação: `grep -n 'Em andamento\|270M–280M\|19 min\|--eval-only' docs/STATUS.md` retorna as ocorrências.
- [x] 1.3 Atualizar `docs/visao/roadmap.md` para v3.3 com Fase 7 em andamento, Fase 8+ com CUDA/DP antecipados, estado atual, calendário e histórico. Verificação: `grep -n 'Versão: 3.3\|Status: em andamento\|270M→280M\|3.3 Dezembro/2026' docs/visao/roadmap.md` retorna as ocorrências.
- [x] 1.4 Atualizar `docs/LEIGOS.md` para v1.1 com explicação leiga da Fase 7, GPU/Kaggle, ganho 2 GPUs e ressalva de qualidade. Verificação: `grep -n 'Versão: 1.1\|Fase 7\|19 minutos' docs/LEIGOS.md` retorna as ocorrências.
- [x] 1.5 Atualizar `docs/README.md` com `pretreino_16k_shards.md`, `treino_1b_kaggle.md` (legado), tokenizer BPE v2/16k e versões dos docs. Verificação: `grep -n 'pretreino_16k_shards\|BPE 16k\|v3.3\|v2.3\|v2.2' docs/README.md` retorna as ocorrências.

## 2. Arquitetura, tokenizer e glossário

- [x] 2.1 Atualizar `docs/arquitetura/componentes.md` para v2.3 com Fase 7 em andamento, stack CUDA/Kaggle/HF, persistência 16k, seção 7.4 do trainer v2, árvore de diretórios e roadmap técnico. Verificação: `grep -n 'Versão: 2.3\|7.4 Pré-treino 16k\|335.059.080\|--gpus 2\|Em andamento' docs/arquitetura/componentes.md` retorna as ocorrências.
- [x] 2.2 Adicionar seção de pré-treino 16k/CUDA em `docs/arquitetura/experimentos.md` com corpus, shards, config, tempos medidos, custo de partida, cota e qualidade pendente. Verificação: `grep -n 'Pré-treino 16k em CUDA\|270M → 280M\|menos de 20 min\|Qualidade: ainda pendente' docs/arquitetura/experimentos.md` retorna as ocorrências.
- [x] 2.3 Adicionar seção BPE 16k em `docs/arquitetura/tokenizer.md` (artefatos, especiais, uso no pré-treino, NFKC e paridade 99,998%). Verificação: `grep -n 'BPE 16k\|<|unk|>\|99,998%\|vocab_sha256' docs/arquitetura/tokenizer.md` retorna as ocorrências.
- [x] 2.4 Atualizar `docs/arquitetura/pretreino_16k_shards.md` com ganho de velocidade medido (qualidade não validada), config exata, custo de partida, projeção de cota, qualidade pendente e retomada oficial de 260M. Verificação: `grep -n 'Ganho de velocidade medido\|2.128 s\|19 min\|Qualidade (ainda pendente)\|260M' docs/arquitetura/pretreino_16k_shards.md` retorna as ocorrências.
- [x] 2.5 Adicionar nota de documento histórico em `docs/arquitetura/treino_1b_kaggle.md`. Verificação: `grep -n 'Documento histórico' docs/arquitetura/treino_1b_kaggle.md` retorna a ocorrência.
- [x] 2.6 Atualizar `docs/visao/glossario.md` para v2.2 com Data Parallel, Checkpoint NATC v1, BPE 16k, Shards uint16 e entradas de Transformer, SLM, Corpus, Tokenizer e CUDA. Verificação: `grep -n 'Versão: 2.2\|Data Parallel (DP)\|Checkpoint NATC v1\|BPE 16k\|Shards uint16' docs/visao/glossario.md` retorna as ocorrências.
- [x] 2.7 Atualizar `docs/DIAGRAMAS.md` e `docs/requisitos/requisitos-futuro.md` com notas de escopo/status da Fase 7 e CUDA/DP antecipados. Verificação: `grep -n 'Fase 7\|pretreino_16k_shards\|Em andamento\|CUDA e data parallel' docs/DIAGRAMAS.md docs/requisitos/requisitos-futuro.md` retorna as ocorrências.

## 3. Contexto para IAs e número comparável

- [x] 3.1 Atualizar `AGENTS.md` com estrutura, comandos de gates/eval/HF/Kaggle, estado da Fase 7, DP 2 GPUs (`--gpus 2`, batch global 8), tempos medidos, custo de partida, cota e qualidade pendente. Verificação: `grep -n 'src/treino\|--gpus 2\|2.128 s\|19 min\|qualidade.*pendente\|270000000' AGENTS.md` retorna as ocorrências.
- [x] 3.2 Atualizar `CLAUDE.md` com estrutura, estado da Fase 7, BPE 16k no chat, trainer CUDA/DP, tempos medidos, qualidade pendente e cota. Verificação: `grep -n 'src/treino\|BPE 16k\|270M→280M\|pendente\|30h' CLAUDE.md` retorna as ocorrências.
- [x] 3.3 Confirmar nos docs a configuração exata do experimento 2 GPUs (`--gpus 2`, batch global 8, gates inalterados) e os números comparáveis (1 GPU ~36 min/10M; 2 GPUs <20 min em 260M→270M e 19 min em 270M→280M; ganho de velocidade ~1,8x com qualidade explicitamente não validada; partida ~40–43 min; projeção de ~4h restantes, não medição; cota 30h/semana). Verificação: `grep -rn '2128 s\|19 min\|~1,8x\|40–43 min\|30h' README.md AGENTS.md CLAUDE.md docs --include='*.md' | grep -v docs/arquivados/` retorna as ocorrências.

## 4. Verificação final

- [x] 4.1 Rodar `openspec validate registrar-pre-treino-16k-cuda` e confirmar sucesso.
- [x] 4.2 Rodar `git diff --check` e confirmar saída vazia.
- [x] 4.3 Conferir cercas de código balanceadas nos `.md` alterados com script Python (número par de linhas iniciadas por três crases).
- [x] 4.4 Rodar `git status --short` e confirmar que só há `.md`, artefatos OpenSpec e `dados/pretok_16k/` untracked; nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou `scripts/`.
- [x] 4.5 Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e confirmar que não há processos de código afetados.

## Workflow follow-up

- Reindexar o GitNexus após o commit de documentação (`node .gitnexus/run.cjs analyze --index-only`).
- Colar a loss do bloco 270M–280M e o holdout de 270M/280M (`--eval-only`) quando disponíveis.
- Arquivar o change somente após revisão e commit da documentação pelo usuário.
