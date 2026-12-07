# Tarefas — registrar-estado-fase-6-chat-natc

## 1. Registro já aplicado no working tree (14 documentos)

- [x] 1.1 Atualizar `README.md` com estado atual, Fase 5/6, NATC v1, BPE v2, flags, artefatos e validações. Verificação: `grep -n 'NATC v1\|BPE v2\|83,0 °C' README.md` retorna as três ocorrências.
- [x] 1.2 Atualizar `AGENTS.md` e `CLAUDE.md` com estrutura, comandos, estado atual e limite térmico. Verificação: `grep -n 'Fase 6 como pipeline\|NATC v1\|83,0 °C' AGENTS.md CLAUDE.md` retorna as ocorrências nos dois arquivos.
- [x] 1.3 Atualizar `docs/STATUS.md` e `docs/visao/roadmap.md` com Fase 6 como pipeline, chat NATC/BPE v2 e decisão térmica. Verificação: `grep -n 'Concluída (pipeline)\|3.2 Dezembro/2026\|83,0 °C' docs/STATUS.md docs/visao/roadmap.md` retorna as ocorrências.
- [x] 1.4 Atualizar `docs/arquitetura/componentes.md` e `docs/arquitetura/experimentos.md` com NATC v1, checkpoints atômicos, testes de borda e benchmark. Verificação: `grep -n '0x4E415443\|--save-every\|83,0 °C' docs/arquitetura/componentes.md docs/arquitetura/experimentos.md` retorna as ocorrências.
- [x] 1.5 Atualizar `docs/arquitetura/tokenizer.md`, `fase5.md`, `sessao_fase6_2026-11-19.md`, `corpus_fase6.md` e `etapa2_persona_resultados.md` com BPE v2, transição Fase 5→6, nota pós-`1e65efe` e caminhos dos `.bin`. Verificação: `grep -n 'BPE v2\|Fase 6 foi fechada\|Atualização posterior\|Localização dos artefatos' docs/arquitetura/*.md` retorna as ocorrências.
- [x] 1.6 Atualizar `docs/LEIGOS.md` e `docs/README.md` com a explicação leiga da Fase 6 e o índice do tokenizer. Verificação: `grep -n 'Fase 6 (A Conversa no Terminal)\|BPE v2' docs/LEIGOS.md docs/README.md` retorna as ocorrências.
- [x] 1.7 Confirmar que nenhum fonte/build foi alterado nessa rodada. Verificação: `git status --short | grep -E '\.(cpp|hpp|h)$|CMakeLists.txt'` não retorna nada.

## 2. Lacunas remanescentes (corrigir no apply)

- [x] 2.1 Corrigir `dados/embeddings/README.md` para distinguir o cache legado do `EmbeddingManager` do chat da Fase 6, que lê NATC v1 diretamente. Verificação: a seção “Pesos e vetores” cita NATC v1 e `grep -n 'NATC v1' dados/embeddings/README.md` retorna.
- [x] 2.2 Atualizar o cabeçalho de `docs/arquitetura/fase4.md` (ROADMAP v3.2, ARQUITETURA v2.2, REQUISITOS v3.2) e adicionar nota de transição para as Fases 5/6. Verificação: `grep -n 'ROADMAP.md v3.2\|REQUISITOS.md v3.2\|Fase 5\|Fase 6' docs/arquitetura/fase4.md` retorna as ocorrências.
- [x] 2.3 Corrigir `docs/visao/glossario.md` para distinguir embeddings `d=64` do Transformer `dim=256` e registrar a Fase 6. Verificação: `grep -n 'dim=256\|d=64\|Fase 6' docs/visao/glossario.md` retorna as ocorrências.
- [x] 2.4 Avaliar `docs/DIAGRAMAS.md`: adicionar nota de escopo (diagramas da Fase 4; pipeline atual em `STATUS.md`) ou um diagrama da Fase 6. Verificação: `grep -n 'Fase 6' docs/DIAGRAMAS.md` retorna a nota, ou a decisão de não alterar fica registrada no change.
- [x] 2.5 Avaliar o RF-34 em `docs/requisitos/requisitos-gerais.md`: manter o critério atual ou refletir treino + checkpoint + inferência. Verificação: `grep -n 'RF-34' docs/requisitos/requisitos-gerais.md` mostra o critério final e a decisão registrada.

## 3. Verificação final

- [x] 3.1 Rodar `grep -rn -iE 'output_pesos\.json\.json|Fase 6 em andamento|falta o modelo completo' README.md AGENTS.md CLAUDE.md docs --include='*.md' | grep -v 'docs/arquivados/'` e confirmar que só aparecem referências históricas ou notas explicativas.
- [x] 3.2 Rodar `git diff --check` e confirmar saída vazia (sem espaços em branco problemáticos).
- [x] 3.3 Verificar cercas de código balanceadas nos `.md` alterados com um script Python que conte as linhas iniciadas por três crases e confirme número par.
- [x] 3.4 Rodar `openspec validate registrar-estado-fase-6-chat-natc` e confirmar sucesso.
- [x] 3.5 Rodar `git status --short` e confirmar que só há `.md` e artefatos OpenSpec; nenhum `.cpp`, `.h` ou `CMakeLists.txt`.
- [x] 3.6 Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e confirmar que não há processos de código afetados.

## Workflow follow-up

- Reindexar o GitNexus após o commit de documentação (`node .gitnexus/run.cjs analyze --index-only`).
- Arquivar o change somente após revisão e commit da documentação pelo usuário.
