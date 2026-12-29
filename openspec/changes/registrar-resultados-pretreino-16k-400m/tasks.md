# Tarefas — registrar-resultados-pretreino-16k-400m

## 1. Registro documental da sessão 260M→400M

- [x] 1.1 Atualizar `README.md` com sessão 260M→400M medida, checkpoint 400M/`final.bin`, tempo total, all-reduce, loss de treino e holdout pendente. Verificação: `grep -n '17.260 s\|270M → 280M\|holdout\|6,656' README.md` retorna as ocorrências.
- [x] 1.2 Atualizar `docs/STATUS.md` com Fase 7 até 400M, piloto executado, desempenho medido, loss de treino e holdout pendente. Verificação: `grep -n '260M→400M\|17.260 s\|6,656\|holdout' docs/STATUS.md` retorna as ocorrências.
- [x] 1.3 Atualizar `docs/arquitetura/experimentos.md` com sessão completa, all-reduce P2P e tabela de loss de treino por bloco/marco, mantendo holdout pendente. Verificação: `grep -n 'Sessão completa medida\|17.260 s\|6,656\|holdout' docs/arquitetura/experimentos.md` retorna as ocorrências.
- [x] 1.4 Atualizar `docs/arquitetura/pretreino_16k_shards.md` substituindo a projeção pela medição e registrando loss de treino e holdout pendente. Verificação: `grep -n 'Sessão completa medida\|17.260 s\|6,656\|holdout' docs/arquitetura/pretreino_16k_shards.md` retorna as ocorrências.

## 2. Versões e documentos relacionados

- [x] 2.1 Atualizar `docs/arquitetura/componentes.md` para v2.4 com treino até 400M, loss de treino e holdout pendente. Verificação: `grep -n 'Versão: 2.4\|260M→400M\|6,656\|holdout' docs/arquitetura/componentes.md` retorna as ocorrências.
- [x] 2.2 Atualizar `docs/visao/roadmap.md` para v3.4 com sessão concluída, loss, próximo passo e histórico 3.4. Verificação: `grep -n 'Versão: 3.4\|3.4 Dezembro/2026\|17.260 s\|holdout' docs/visao/roadmap.md` retorna as ocorrências.
- [x] 2.3 Atualizar `docs/visao/glossario.md` para v2.3 com Data Parallel e SLM até 400M e holdout pendente. Verificação: `grep -n 'Versão: 2.3\|17.260 s\|holdout' docs/visao/glossario.md` retorna as ocorrências.
- [x] 2.4 Atualizar `docs/LEIGOS.md` para v1.2 com a explicação leiga do treino até 400M, loss ~6,6 e avaliação pendente. Verificação: `grep -n 'Versão: 1.2\|400 milhões\|6,6\|avaliação' docs/LEIGOS.md` retorna as ocorrências.
- [x] 2.5 Atualizar `docs/README.md`, `docs/DIAGRAMAS.md`, `docs/requisitos/requisitos-futuro.md`, `AGENTS.md` e `CLAUDE.md` com as novas versões e o estado até 400M. Verificação: `grep -rn 'v3.4\|v2.4\|v2.3\|260M→400M\|log360_400' docs/README.md docs/DIAGRAMAS.md docs/requisitos/requisitos-futuro.md AGENTS.md CLAUDE.md` retorna as ocorrências.

## 3. Verificação final

- [x] 3.1 Rodar `openspec validate registrar-resultados-pretreino-16k-400m` e confirmar sucesso.
- [x] 3.2 Rodar `git diff --check` e confirmar saída vazia.
- [x] 3.3 Conferir cercas de código balanceadas nos `.md` alterados com script Python.
- [x] 3.4 Rodar `git status --short` e confirmar que só há `.md`, artefatos OpenSpec, `dados/pretok_16k/` e `log360_400.txt` untracked; nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou `scripts/`.
- [x] 3.5 Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e confirmar que não há processos de código afetados.
- [x] 3.6 Commit da documentação e reindexação do GitNexus (`analyze --index-only`).

## Workflow follow-up

- Medir o holdout de 270M, 280M e 400M com `--eval-only` e registrar os resultados; enquanto isso, manter "qualidade não validada".
- `log360_400.txt` permanece fora do Git.
