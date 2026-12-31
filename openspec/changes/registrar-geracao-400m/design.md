# Design — registrar-geracao-400m

## Context

O holdout de 260M/270M/280M/400M já foi registrado e mostra melhora monotônica
(ppl 1254,79 → 934,927). Falta registrar a qualidade de geração do checkpoint
de 400M. O usuário executou a geração com `ckpt_tok000400002410.bin` e BPE 16k
nos três prompts fixos (`Oi Natacha`, `Como vai`, `O que você acha`, limite de
50 tokens) e enviou a saída completa.

Fatos observados:

- As três saídas ecoam o prompt e continuam com texto fragmentado.
- Há trechos reconhecíveis de português — inclusive jurídico (`NO RECURSO
  EXTRAORDINÁRIO COM AGRAVO REGIMENTAL EM`) — misturados a tokens Unicode
  raros/estrangeiros (coreano, japonês, chinês, tibetano, cingalês, georgiano,
  cuneiforme, emoji) e pontuação quebrada.
- `Oi Natacha` e `O que você acha` compartilham o mesmo começo de continuação
  (`LÚCIA - ɚ(citar o juros de Mod...`), indicando baixa sensibilidade ao
  prompt.
- Não há diálogo coerente; a qualidade de geração continua não concluída.

## Goals / Non-Goals

**Goals:**

- Guardar as amostras completas em `docs/arquitetura/experimentos.md`.
- Registrar a leitura qualitativa em todos os documentos canônicos.
- Manter a distinção entre melhora de holdout e qualidade de geração.
- Manter o escopo restrito a `.md` e OpenSpec.

**Non-Goals:**

- Não alterar código-fonte, headers, build ou scripts.
- Não rodar treino ou geração (não há GPU/checkpoints neste ambiente).
- Não declarar qualidade de diálogo alcançada.
- Não versionar `log360_400.txt` nem `dados/pretok_16k/`.

## Decisions

### 1. Amostras completas em um único documento canônico

`docs/arquitetura/experimentos.md` guarda as três saídas completas em bloco de
código; os demais documentos resumem o resultado e apontam para ele.

### 2. Holdout melhorou, geração não

O holdout cai de 7,13472 para 6,84047 por token, mas a geração continua
incoerente. Os documentos registram os dois fatos juntos e não tratam a melhora
quantitativa como qualidade de conversa.

### 3. Versões documentais

`ROADMAP.md` → v3.6 (novo histórico 3.6), `ARQUITETURA`/`componentes.md` → v2.6,
`GLOSSARIO.md` → v2.5, `LEIGOS.md` → v1.4, com referências cruzadas ajustadas
em `docs/README.md` e cabeçalhos.

### 4. `skip_specs: true`

Mudança exclusivamente documental, sem alteração de comportamento.

## Inventário de documentos atualizados

| Arquivo | O que mudou |
|---|---|
| `README.md` | Estado atual, Fase 7, seção de qualidade com resumo e ponteiro para as amostras |
| `docs/STATUS.md` | Fase 7, retomada/checkpoints e holdout com a geração do 400M |
| `docs/arquitetura/experimentos.md` | Nova subseção com as três amostras completas e leitura |
| `docs/arquitetura/pretreino_16k_shards.md` | Holdout e estado atual com a geração incoerente do 400M |
| `docs/arquitetura/componentes.md` | v2.6; Fase 7, seção 7.4 e meta paralela |
| `docs/visao/roadmap.md` | v3.6; checklist, em andamento, próximo passo, histórico 3.6 |
| `docs/visao/glossario.md` | v2.5; Data Parallel e SLM com a geração do 400M |
| `docs/LEIGOS.md` | v1.4; explicação leiga do teste com 3 frases e saída embaralhada |
| `docs/README.md` | Versões de roadmap, glossário e componentes |
| `docs/DIAGRAMAS.md` | Nota de escopo com geração do 400M incoerente |
| `docs/requisitos/requisitos-futuro.md` | Status da Fase 7 com a geração exercitada |
| `AGENTS.md` | Estado da Fase 7 com as amostras e a leitura |
| `CLAUDE.md` | Estado da Fase 7 com as amostras e a leitura |

## Risks / Trade-offs

- **Exagerar a melhora do holdout** → registrar explicitamente que a geração
  continua incoerente e que qualidade de diálogo não foi alcançada.
- **Duplicar demais as amostras** → completas apenas em `experimentos.md`;
  resumo nos demais.
- **Escopo indevido** → validar `git status --short` e recusar alterações em
  `.cpp`, `.h`, `.cu`, `CMakeLists.txt`, `scripts/`.

## Migration Plan

1. Aplicar as edições documentais e criar este change.
2. Rodar `git diff --check`, checar cercas de código e conferir `git status`.
3. Rodar `openspec validate registrar-geracao-400m`.
4. Rodar `node .gitnexus/run.cjs detect-changes --scope all --repo .` e
   confirmar que só há documentação.
5. Commitar a documentação e reindexar o GitNexus.
