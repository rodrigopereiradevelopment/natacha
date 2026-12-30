# Proposta de Mudança — registrar-holdout-pretreino-16k

## Why

O change anterior `registrar-resultados-pretreino-16k-400m` registrou a sessão
260M→400M e a loss de treino, mas deixou o holdout de 270M/280M/400M como
pendente e a qualidade como não validada. O usuário forneceu os resultados do
`--eval-only` em 2 GPUs T4 para 260M, 270M, 280M e 400M sobre o holdout
congelado `dados/corpus_mix/mix_holdout.txt`.

Sem esta atualização, os documentos canônicos continuam dizendo que o holdout
está pendente e não registram a melhora monotônica medida entre 260M e 400M.

## What Changes

- Registrar o holdout medido em 30/12/2026 com `--eval-only` em 2 GPUs Tesla T4
  (`1.370` sequências válidas, `517.757` tokens):
  - 260M (`ckpt_tok000260001328.bin`): loss/token `7,13472`, perplexidade
    `1254,79`, loss/sequência `7,11442`;
  - 270M (`ckpt_tok000270002149.bin`): `7,06134`, `1166`, `7,04187`;
  - 280M (`ckpt_tok000280000570.bin`): `7,01155`, `1109,37`, `6,99173`;
  - 400M (`ckpt_tok000400002410.bin`): `6,84047`, `934,927`, `6,82166`.
- Registrar a leitura: melhora monotônica de 260M a 400M (loss/token −0,29425,
  ~4,1%; perplexidade −25,5%), mas perdas absolutas ainda altas (ppl ~935 em
  400M) e amostras de geração do log ainda incoerentes; qualidade de diálogo
  não concluída.
- Distinguir explicitamente a loss de treino por lote (`batch=8`, ~6,6–6,68, sem
  melhora sustentada) da loss de holdout (`--eval-only`, 7,13472 → 6,84047).
- Substituir "holdout pendente" / "qualidade não validada" por "holdout medido"
  nos documentos canônicos, mantendo "geração ainda incoerente".
- Atualizar versões: `ROADMAP.md` → v3.5, `componentes.md` → v2.5,
  `GLOSSARIO.md` → v2.4, `LEIGOS.md` → v1.3.
- **Não alterar** código-fonte, headers, build ou scripts.

## Capabilities

### New Capabilities

Nenhuma. Mudança exclusivamente documental; `.openspec.yaml` declara
`skip_specs: true`.

### Modified Capabilities

Nenhuma. O comportamento do treinador e do chat não muda.

## Impact

- Documentos `.md`: `README.md`, `docs/STATUS.md`, `docs/LEIGOS.md`,
  `docs/README.md`, `docs/DIAGRAMAS.md`,
  `docs/requisitos/requisitos-futuro.md`,
  `docs/arquitetura/componentes.md`, `docs/arquitetura/experimentos.md`,
  `docs/arquitetura/pretreino_16k_shards.md`, `docs/visao/roadmap.md`,
  `docs/visao/glossario.md`, `AGENTS.md` e `CLAUDE.md`.
- Artefatos OpenSpec deste change.
- `log360_400.txt` e `dados/pretok_16k/` permanecem fora do Git.
- Nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou script alterado.
