# Tarefas — registrar-decisao-pretreino-400m

## 1. Registro documental da decisão

- [x] 1.1 Adicionar a seção “Decisão de Pré-Treino — Natacha (Marco 400M)” em `docs/arquitetura/experimentos.md` com tabela, origem dos marcos, lacunas, normalização `/100M`, geração, hipóteses e critério provisório.
- [x] 1.2 Marcar 300M/350M como histórico não pareado (`avaliacao_holdout.tsv`) e registrar a nota do salto 280M→400M com a soma dos três intervalos.
- [x] 1.3 Registrar os parâmetros da rodada de geração (`vocab_sha256`, `max_tokens=50`, `seed=42`, `temp=0,8`, `top_k` ausente/ilimitado) e a ressalva de que são fixos do código do trainer.
- [x] 1.4 Adicionar resumo da decisão com ponteiro para `experimentos.md` no `README.md`.
- [x] 1.5 Adicionar ressalva de pareamento de 300M/350M e ponteiro para o critério provisório em `docs/arquitetura/pretreino_16k_shards.md`.

## 2. Verificação final

- [x] 2.1 Rodar `openspec validate registrar-decisao-pretreino-400m` e confirmar sucesso.
- [x] 2.2 Rodar `git diff --check` e confirmar saída vazia.
- [x] 2.3 Conferir cercas de código balanceadas nos `.md` alterados com script Python.
- [x] 2.4 Rodar `git status --short` e confirmar que só há `.md`, artefatos OpenSpec, `dados/pretok_16k/` e `log360_400.txt` untracked; nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou `scripts/`.
- [x] 2.5 Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e confirmar que não há processos de código afetados.
- [x] 2.6 Commitar a documentação e reindexar o GitNexus (`analyze --index-only`).

## Workflow follow-up

- `avaliacao_holdout.tsv` não foi localizado; se aparecer depois, confirmar se 300M/350M usaram o mesmo holdout/vocab/GPU e atualizar a origem na tabela.
- Próximo passo técnico: executar o teste de separação (seed/temperatura com mesmo prompt e `vocab_sha256`), medir a fração de tokens não-ASCII/lixo em amostras pareadas e decidir a continuidade rumo a 1,5B com série uniforme.
