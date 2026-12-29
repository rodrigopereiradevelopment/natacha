# Design — registrar-resultados-pretreino-16k-400m

## Context

O change anterior `registrar-pre-treino-16k-cuda` registrou o pré-treino 16k em
CUDA/Kaggle até 280M, com a loss do bloco 270M–280M e o holdout de 270M/280M
como pendências. O usuário forneceu agora o log bruto `log360_400.txt` (2,2 MB,
não versionado), que cobre a retomada de `ckpt_tok000260001328.bin` +
`estado.json` (260M) até o marco de 400M.

Fatos extraídos do log:

- Início da retomada: `epoca=1 pos=716520 gtok=260001328 step=89565
  gpus_estado=1 gpus_atual=2`; gates P2–P9 executados e OK antes do treino.
- Fim: `Epoch 1 loss=6.656 tok=400002410 1.726e+04s`; 17.260 s de treino.
- Checkpoints de 270M a 400M a cada ~10M, rotação `--keep 3` terminando com
  380M (`ckpt_tok000380000842.bin`), 390M (`ckpt_tok000390000470.bin`) e 400M
  (`ckpt_tok000400002410.bin`); `final.bin` salvo.
- Data parallel: `[dp] all-reduce total: avg=35.8 ms max=36.3 ms passos=47863
  caminho=P2P`, batch global 8 (4 seqs/GPU).
- Loss de treino por lote (`batch=8`, linhas `tok=... loss=...`): 260M–270M
  média ~6,601 (faixa 6,580–6,664); 270M–280M média ~6,656 (faixa 6,621–6,673;
  último lote 6,673); 280M–290M média ~6,677 (faixa 6,673–6,679); 290M–300M
  ~6,678; depois desce lentamente até 6,656 em 400M. Marcos: 270M 6,621;
  280M 6,673; 300M 6,676; 350M 6,660; 400M 6,656.
- O log não contém linhas de `--eval-only`/holdout; as amostras de geração do
  fim do log continuam incoerentes.

## Goals / Non-Goals

**Goals:**

- Registrar a conclusão da sessão 260M→400M como medição (não mais projeção).
- Registrar a loss de treino do bloco 270M–280M e dos marcos até 400M, com a
  ressalva de que é loss de treino por lote, não holdout.
- Manter "qualidade não validada" como estado real: holdout de 270M/280M/400M
  com `--eval-only` pendente e geração incoerente.
- Manter o escopo restrito a `.md` e OpenSpec; `log360_400.txt` fica fora do Git.

**Non-Goals:**

- Não alterar código-fonte, headers, build ou scripts.
- Não rodar treino ou avaliação (checkpoints não estão neste ambiente).
- Não declarar melhora de qualidade nem de generalização.
- Não versionar o log bruto de 2,2 MB.

## Decisions

### 1. Treino concluído até 400M, qualidade não

A Fase 7 continua "em andamento": o treino chegou a 400M, mas holdout e
qualidade de geração seguem sem validação. Os documentos registram ambos os
fatos.

### 2. Loss de treino por lote é evidência fraca e é rotulada como tal

O log imprime a loss de um lote (`batch=8`) a cada ~10 passos; os números são
registrados como "loss de treino por lote (batch=8)" com médias/faixas por
bloco, sem tratá-los como loss de validação ou holdout.

### 3. Projeção vira medição

A projeção anterior (~4h para 120M restantes) é substituída pela medição da
sessão: 17.260 s (~4h47m40s) para 140.001.082 tokens, ~20,5 min/10M em média.
O ganho de velocidade de ~1,8x contra 1 GPU permanece marcado como "qualidade
não validada".

### 4. Versões documentais

`ROADMAP.md` → v3.4 (novo histórico 3.4), `ARQUITETURA`/`componentes.md` → v2.4,
`GLOSSARIO.md` → v2.3, `LEIGOS.md` → v1.2, com referências cruzadas ajustadas
em `docs/README.md` e cabeçalhos.

### 5. `skip_specs: true`

Mudança exclusivamente documental, sem alteração de comportamento.

## Inventário de documentos atualizados

| Arquivo | O que mudou |
|---|---|
| `README.md` | Trabalho atual, Fase 7, objetivo imediato, checkpoints/final, tabela de tempo com 260M→400M, loss de treino e holdout pendente |
| `docs/STATUS.md` | Fase 7, piloto 260M→400M executado, desempenho medido, loss de treino, holdout pendente |
| `docs/arquitetura/experimentos.md` | Sessão completa, all-reduce, tabela de loss por bloco/marco, qualidade/holdout pendente |
| `docs/arquitetura/pretreino_16k_shards.md` | Sessão medida (não projeção), loss de treino, estado atual até 400M, holdout pendente |
| `docs/arquitetura/componentes.md` | v2.4; Fase 7 até 400M, loss, checkpoint 400M, holdout pendente |
| `docs/visao/roadmap.md` | v3.4; checklist, em andamento, próximo passo, histórico 3.4 |
| `docs/visao/glossario.md` | v2.3; Data Parallel e SLM com sessão 260M→400M e holdout pendente |
| `docs/LEIGOS.md` | v1.2; explicação leiga do treino até 400M, loss ~6,6 e avaliação pendente |
| `docs/README.md` | Versões de roadmap, glossário e componentes |
| `docs/DIAGRAMAS.md` | Nota de escopo com treino 260M→400M e qualidade pendente |
| `docs/requisitos/requisitos-futuro.md` | Status da Fase 7 com treino até 400M e holdout pendente |
| `AGENTS.md` | Estado da Fase 7 até 400M, 17.260 s, loss, holdout pendente e log fora do Git |
| `CLAUDE.md` | Estado da Fase 7 até 400M, loss, holdout pendente e log fora do Git |

## Risks / Trade-offs

- **Confundir loss de treino com qualidade** → rotular explicitamente como loss
  de treino por lote (`batch=8`), não holdout, e manter "qualidade não validada".
- **Faltarem números de holdout** → registrados como pendentes; nenhum doc
  declara melhora de qualidade.
- **Escopo indevido** → validar `git status --short` e recusar alterações em
  `.cpp`, `.h`, `.cu`, `CMakeLists.txt`, `scripts/`.
- **Log bruto no Git** → permanece untracked; não é adicionado ao commit.

## Migration Plan

1. Aplicar as edições documentais e criar este change.
2. Rodar `git diff --check`, checar cercas de código e conferir `git status`.
3. Rodar `openspec validate registrar-resultados-pretreino-16k-400m`.
4. Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e
   confirmar que só há documentação.
5. Commitar a documentação e reindexar o GitNexus.
