# Tarefas — registrar-holdout-pretreino-16k

## 1. Registro documental do holdout

- [x] 1.1 Atualizar `README.md` com a tabela de holdout 260M/270M/280M/400M e a leitura honesta (melhora monotônica, perdas absolutas altas, geração incoerente).
- [x] 1.2 Atualizar `docs/STATUS.md` com a tabela de holdout, comando/GPUs e status da Fase 7.
- [x] 1.3 Atualizar `docs/arquitetura/experimentos.md` com a tabela de holdout e a distinção entre loss de treino por lote e holdout.
- [x] 1.4 Atualizar `docs/arquitetura/pretreino_16k_shards.md` com o holdout medido e o estado atual até 400M.

## 2. Versões e documentos relacionados

- [x] 2.1 Atualizar `docs/arquitetura/componentes.md` para v2.5 com o holdout medido.
- [x] 2.2 Atualizar `docs/visao/roadmap.md` para v3.5 com o holdout medido e histórico 3.5.
- [x] 2.3 Atualizar `docs/visao/glossario.md` para v2.4 com Data Parallel e SLM registrando o holdout.
- [x] 2.4 Atualizar `docs/LEIGOS.md` para v1.3 com a explicação leiga do holdout.
- [x] 2.5 Atualizar `docs/README.md`, `docs/DIAGRAMAS.md`, `docs/requisitos/requisitos-futuro.md`, `AGENTS.md` e `CLAUDE.md` com as novas versões e o holdout medido.

## 3. Verificação final

- [x] 3.1 Rodar `openspec validate registrar-holdout-pretreino-16k` e confirmar sucesso.
- [x] 3.2 Rodar `git diff --check` e confirmar saída vazia.
- [x] 3.3 Conferir cercas de código balanceadas nos `.md` alterados com script Python.
- [x] 3.4 Rodar `git status --short` e confirmar que só há `.md`, artefatos OpenSpec, `dados/pretok_16k/` e `log360_400.txt` untracked; nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou `scripts/`.
- [x] 3.5 Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e confirmar que não há processos de código afetados.
- [x] 3.6 Commit da documentação e reindexação do GitNexus (`analyze --index-only`).

## Workflow follow-up

- Quando as amostras de geração do checkpoint de 400M forem enviadas, registrar a avaliação qualitativa mantendo a distinção entre holdout e geração.
- `log360_400.txt` e `dados/pretok_16k/` permanecem fora do Git.
