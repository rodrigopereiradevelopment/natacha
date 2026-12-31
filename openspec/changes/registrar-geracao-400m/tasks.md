# Tarefas — registrar-geracao-400m

## 1. Registro documental da geração do 400M

- [x] 1.1 Atualizar `docs/arquitetura/experimentos.md` com as três amostras completas e a leitura qualitativa.
- [x] 1.2 Atualizar `README.md` com o resumo da geração do checkpoint de 400M e ponteiro para as amostras.
- [x] 1.3 Atualizar `docs/STATUS.md` com a geração exercitada nos 3 prompts fixos e a conclusão de incoerência.
- [x] 1.4 Atualizar `docs/arquitetura/pretreino_16k_shards.md` com a geração do 400M e o estado atual.

## 2. Versões e documentos relacionados

- [x] 2.1 Atualizar `docs/arquitetura/componentes.md` para v2.6 com a geração do 400M.
- [x] 2.2 Atualizar `docs/visao/roadmap.md` para v3.6 com a geração do 400M e histórico 3.6.
- [x] 2.3 Atualizar `docs/visao/glossario.md` para v2.5 com Data Parallel e SLM registrando a geração.
- [x] 2.4 Atualizar `docs/LEIGOS.md` para v1.4 com a explicação leiga do teste de geração.
- [x] 2.5 Atualizar `docs/README.md`, `docs/DIAGRAMAS.md`, `docs/requisitos/requisitos-futuro.md`, `AGENTS.md` e `CLAUDE.md`.

## 3. Verificação final

- [x] 3.1 Rodar `openspec validate registrar-geracao-400m` e confirmar sucesso.
- [x] 3.2 Rodar `git diff --check` e confirmar saída vazia.
- [x] 3.3 Conferir cercas de código balanceadas nos `.md` alterados com script Python.
- [x] 3.4 Rodar `git status --short` e confirmar que só há `.md`, artefatos OpenSpec, `dados/pretok_16k/` e `log360_400.txt` untracked; nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou `scripts/`.
- [x] 3.5 Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e confirmar que não há processos de código afetados.
- [x] 3.6 Commit da documentação e reindexação do GitNexus (`analyze --index-only`).

## Workflow follow-up

- `log360_400.txt` e `dados/pretok_16k/` permanecem fora do Git.
- Próximo passo técnico: decidir a continuidade do treino (mais tokens, ajustes de otimização/arquitetura) antes de qualquer nova alegação de qualidade de geração.
