# Design — registrar-estado-fase-6-chat-natc

## Context

Ver `proposal.md` para a motivação. O estado atual foi confirmado no código e no grafo:

- HEAD do repositório: `1e65efe` (`feat(chat): reescreve chat_cli com leitura NATC v1, BPE v2 e validacao de entrada`).
- GitNexus reindexado em `--index-only`: 186 arquivos, **1.984 símbolos**, **3.270 arestas**, 79 clusters e **58 fluxos**.
- `detect_changes({scope: "all"})`: 14 arquivos alterados, 66 seções de documentação tocadas, **0 processos de código afetados**, risco `low`.
- O working tree contém 14 documentos já atualizados e nenhum `.cpp`, `.h` ou `CMakeLists.txt` alterado.

O change é documental. O `.openspec.yaml` usa `skip_specs: true` porque nenhum comportamento de sistema muda; specs descrevem comportamento, não o texto da documentação.

## Goals / Non-Goals

**Goals:**

- Formalizar o estado da Fase 6 e do chat NATC v1/BPE v2 em um change OpenSpec rastreável.
- Deixar explícito o que está concluído (pipeline) e o que não está (qualidade de geração).
- Mapear os documentos que ainda precisam de correção para não contradizer o código.
- Preservar os fatos verificáveis: formato NATC v1, BPE v2, flags, validações, artefatos e limite térmico.
- Manter o escopo restrito a `.md` e artefatos OpenSpec.

**Non-Goals:**

- Não alterar código-fonte, headers ou build.
- Não treinar, gerar ou reavaliar o modelo nesta etapa.
- Não afirmar que a qualidade de diálogo foi atingida.
- Não reescrever documentos históricos de planejamento como se fossem status atual.
- Não executar `git add` nem `git commit`.

## Decisions

### 1. Fase 6 é “pipeline concluído”, não “qualidade concluída”

O modelo treina, salva/recarrega NATC v1 e gera tokens; a saída continua incoerente. A documentação deve separar **encanamento** de **qualidade**. Alternativa descartada: declarar a Fase 6 “concluída” sem qualificador — isso contradiz o comportamento observado nos seis checkpoints.

### 2. NATC v1 é a fonte de verdade do chat

O `chat_cli.cpp` lê o `.bin` diretamente e não depende de `output_pesos.json.json`. Formato registrado:

| Campo | Valor |
|---|---|
| `magic` | `0x4E415443` (`NATC`) |
| `version` | `1` |
| `vocab` | `8000` |
| `dim` | `256` |
| `layers` | `4` |
| `max_seq` | `128` |
| `ff` | `1024` |
| Tamanho | `58.371.176` bytes |

### 3. BPE v2 é o vocabulário do Transformer

`dados/embeddings/holdout/fase6/bpe_v2/vocab.json` (8000 tokens): `<unk>=0`, `<s>=1`, `</s>=2`, `<pad>=3`, marcador `▁` como **sufixo** de fim de palavra. A ordem dos merges é inferida dos IDs do `vocab.json`; se o vocabulário for regenerado, a premissa precisa ser revalidada contra o SentencePiece.

### 4. Artefatos de peso ficam fora do Git

Os `.bin` ficam em `/home/rodrigo/natacha_artefatos/`. O repositório guarda o código, a documentação e os corpora pequenos; não versiona binários grandes.

### 5. Treino sequencial e teto térmico

O `main_train_eigen` roda em 1 thread e atinge **83,0 °C** no `Package id 0` (`high = 85,0 °C`). O paralelismo multi-thread em CPU foi adiado nesta etapa. Alternativa descartada: paralelizar agora, com risco térmico sem ganho de qualidade imediato.

### 6. Documentos históricos não são reescritos

Planos e notas datadas (`plano_*.md`, `sessao_fase6_2026-11-19.md`, `corpus_fase6.md`) permanecem como registro do processo. Quando necessário, recebem **nota de atualização** apontando para `docs/STATUS.md`, em vez de ter o texto original apagado.

### 7. `skip_specs: true` em vez de inventar capability

Não há mudança de comportamento. Criar uma spec artificial só para validar o change contradiz a orientação do schema. A proposta registra explicitamente a ausência de capabilities.

## Inventário de documentos

### Já atualizados no working tree (14)

| Arquivo | Conteúdo registrado |
|---|---|
| `README.md` | Estado atual, badges, Fase 5/6, seção de chat/treino, NATC v1, BPE v2, flags, artefatos e validações |
| `AGENTS.md` | Contexto para IAs, estrutura, comandos, estado, artefatos e limite térmico |
| `CLAUDE.md` | Contexto, build, chat e estado atual |
| `docs/README.md` | Índice do tokenizer (ICU + BPE v2) |
| `docs/STATUS.md` | Fase 6 como pipeline, chat NATC/BPE v2, artefatos e benchmark |
| `docs/visao/roadmap.md` | Fase 6 como pipeline, estado atual, decisão térmica e versão 3.2 |
| `docs/arquitetura/componentes.md` | Fases 5/6, NATC v1, checkpoints e seção do chat |
| `docs/arquitetura/experimentos.md` | Fechamento da Fase 6, `--save-every`, testes de borda, geração e benchmark |
| `docs/arquitetura/tokenizer.md` | Especificação do BPE v2, especiais, `▁`, encode/decode e validação |
| `docs/arquitetura/fase5.md` | Transição Fase 5 → Fase 6 e o que a Fase 6 entregou |
| `docs/arquitetura/sessao_fase6_2026-11-19.md` | Nota de atualização pós-`1e65efe` |
| `docs/arquitetura/corpus_fase6.md` | Correção sobre avaliação do Transformer e nota do sampler |
| `docs/arquitetura/etapa2_persona_resultados.md` | Localização real dos `.bin` e formato NATC v1 |
| `docs/LEIGOS.md` | Explicação leiga da Fase 6 e do chat no terminal |

### Lacunas remanescentes (a corrigir no apply)

| Arquivo | Problema | Correção proposta |
|---|---|---|
| `dados/embeddings/README.md` | A seção “Pesos e vetores” ainda descreve o cache do `EmbeddingManager` e a inicialização do chat antigo (~12 s → ~0,1 s), sem mencionar NATC. | Deixar claro que o cache é do fluxo legado de embeddings e que o chat da Fase 6 lê NATC v1 diretamente. |
| `docs/arquitetura/fase4.md` | Cabeçalho referencia `ROADMAP.md v3.1`, `ARQUITETURA.md v2.1` e `REQUISITOS.md v3.1`; não há transição para as Fases 5/6. | Atualizar as versões canônicas e adicionar nota curta de que as Fases 5 e 6 foram concluídas depois. |
| `docs/visao/glossario.md` | “A Natacha usa dimensão d=64” mistura embeddings (d=64) com o Transformer (dim=256); o verbete Transformer não registra a Fase 6. | Distinguir embedding `d=64` de Transformer `dim=256` e registrar o pipeline da Fase 6. |
| `docs/DIAGRAMAS.md` | O cabeçalho ancora os diagramas na Fase 4; não indica que o pipeline atual é a Fase 6. | Adicionar nota de escopo (diagramas de classes da Fase 4; pipeline atual em `STATUS.md`) ou diagrama da Fase 6. |
| `docs/requisitos/requisitos-gerais.md` | RF-34 tem critério de aceite apenas de “forward pass completo”, sem treino/checkpoint/inferência. | Avaliar no apply se o critério deve refletir o pipeline; não é obrigatório para este registro. |

### Estado no working tree (2026-12-06)

As lacunas de `dados/embeddings/README.md`, `docs/arquitetura/fase4.md`, `docs/visao/glossario.md` e `docs/DIAGRAMAS.md` já foram corrigidas. O RF-34 foi avaliado com as implementações [P8] (loss + backward GPU), [P9] (SGD GPU) e [P12] (loop de treino em lote GPU) já commitadas: o critério atual ("forward pass completo") permanece válido, pois foi satisfeito em [P7]; as novas etapas estendem o pipeline para treino, backward e otimização na GPU, mas não alteram o requisito funcional fundamental do Transformer. A decisão de manter o critério atual fica registrada; nenhuma mudança no `docs/requisitos/requisitos-gerais.md` é necessária para o RF-34.

O RF-34 permanece em aberto como decisão de requisito, não como bloqueio do registro documental.

### Preservados como históricos ou de longo prazo (sem alteração)

- `docs/arquitetura/plano_*.md`, `plano_expansao_corpus.md`, `metodologia_corpus.md`: planejamento/histórico.
- `docs/visao/mobile_first.md`, `personalidade.md`, `felix.md`, `casa.md`, `monetizacao.md`, `quantum_theory.md`: visão de futuro.
- `docs/arquitetura/agente-dev.md`, `modo_agente.md`, `integracoes.md`: fases futuras/propostas.
- `docs/arquivados/*`: material arquivado.
- `docs/REFERENCIAS.md`, `LICENSES.md`: referência/licenciamento, não status de fase.

## Risks / Trade-offs

- **Documento remanescente contradiz o estado real** → as lacunas acima entram em `tasks.md`; o apply deve corrigi-las antes de arquivar o change.
- **Documento histórico lido como status atual** → notas datadas apontam para `docs/STATUS.md`; não reescrever o texto original.
- **GitNexus volta a ficar stale** → reindexar após o commit; `detect_changes` serve para confirmar que só há docs.
- **Premissa do BPE v2** (ordem de merges inferida dos IDs) → revalidar contra o SentencePiece se o vocabulário for regenerado.
- **Escopo indevido** → validar `git status --short` e recusar qualquer `.cpp`, `.h` ou `CMakeLists.txt` alterado.
- **Change documental sem spec** → `skip_specs: true` é intencional; `openspec validate` deve aceitar. Se não aceitar, revisar o schema antes de criar spec artificial.

## Migration Plan

1. Aplicar as correções das lacunas remanescentes (somente `.md`).
2. Rodar `grep` de padrões obsoletos (`output_pesos.json.json`, “Fase 6 em andamento”, “falta o modelo”).
3. Rodar `git diff --check` e conferir cercas de código.
4. Rodar `openspec validate registrar-estado-fase-6-chat-natc`.
5. Revisar `git status --short`; o commit de documentação é feito pelo usuário, separadamente.

## Open Questions

- O RF-34 deve ganhar um critério de aceite de pipeline (treino + checkpoint + inferência) ou permanece como requisito funcional genérico?
- Vale adicionar um diagrama Mermaid da Fase 6 em `docs/DIAGRAMAS.md` agora ou apenas a nota de escopo?
- Os planos históricos (`plano_50k_tokens.md`, `plano_corpus_externo.md`) devem receber um banner “documento histórico” ou basta a referência a `STATUS.md`?
