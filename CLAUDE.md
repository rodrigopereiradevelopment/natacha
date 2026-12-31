# CLAUDE.md — Contexto para Claude

## Projeto
Projeto de pesquisa em C++17 que implementa redes neurais do zero. O estado
atual vai até a **Fase 6 como pipeline**: Transformer completo, treino,
checkpoints NATC v1 e chat de terminal com BPE v2. A geração ainda é
incoerente; melhorar a qualidade é escopo da Fase 7.

## Build
```bash
cmake -B build -S .
cmake --build build
cmake --build build --target natacha_chat
```

## Testes
```bash
ctest --test-dir build
```

## Chat
```bash
./build/natacha_chat --pesos /home/rodrigo/natacha_artefatos/fase6_encadeamento_smoke/ft_encadeado.bin \
    --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
    --max-tokens 40 --temp 0.8 --top-k 40 --seed 42
```

## Estrutura
- `include/natacha/` — Headers
- `src/core/` — Neurônio e MLP
- `src/embeddings/` — Word2Vec, tokenizer, BPE e treino do Transformer
- `src/rnn/` — LSTM/RNN
- `src/attention/` — Attention, MHA, LayerNorm, FeedForward e Block
- `src/attention_eigen/` — Atenção 2D em Eigen
- `src/treino/` — Trainer v2 CUDA (`main_train_cuda_v2.cu`)
- `scripts/treino/` — pretokenização, Kaggle, marcos HF e teste DP
- `tests/` — Testes unitários
- `chat_cli.cpp` — Chat de terminal (NATC v1 + BPE v2)
- `third_party/` — Libs externas

## Estado atual (Dezembro/2026)
- Fase 5 concluída; Fase 6 fechada como pipeline (treino + NATC v1 + chat).
- NATC v1: `magic 0x4E415443`, `version 1`, `vocab=8000`, `dim=256`, `layers=4`,
  `max_seq=128`, `ff=1024`, `58.371.176` bytes.
- BPE v2: `holdout/fase6/bpe_v2/vocab.json`, 8000 tokens, marcador `▁` como
  sufixo, especiais `<unk>=0`, `<s>=1`, `</s>=2`, `<pad>=3`.
- Chat lê o `.bin` diretamente; não depende de `output_pesos.json.json`. Aceita
  BPE v2 (padrão) e BPE 16k (`--vocab dados/embeddings/bpe_16k/vocab_16k.json`).
- Checkpoints `.bin` ficam fora do Git em `/home/rodrigo/natacha_artefatos/` e,
  na Fase 7, em `/kaggle/working/natacha_ckpts/` (marcos 270M–400M no HF).
- Fase 7 em andamento: pré-treino 16k (`16k / 512d / 8L / ff=2048 / max_seq=512
  / heads=1`, ~41,9M parâmetros; NATC v1 de 335.059.080 bytes por checkpoint),
  corpus mix de ~1,5B tokens em 23 shards uint16, trainer CUDA v2
  (`--pretok`, `--gpus 1|2`, `--gates-only` P2–P9, `--eval-only` holdout na GPU
  com fallback `--eval-cpu`, retomada por `estado.json` bit-a-bit em 1 GPU).
  Piloto no Kaggle rodou de 260M (`ckpt_tok000260001328.bin` + `estado.json`)
  até 400M em 2 GPUs (17.260 s / ~4h47m40s), gerando `ckpt_tok000400002410.bin`
  e `final.bin` (rotação local com 380M/390M/400M; log bruto não versionado em
  `log360_400.txt`). Data parallel 2 GPUs com `--batch 8` global: bloco
  270M→280M em 19 min contra ~36 min em 1 GPU (~1,8x); all-reduce P2P avg
  35,8 ms em 47.863 passos. Loss de treino por lote: bloco 270M–280M média
  ~6,656 (faixa 6,621–6,673; 260M–270M ~6,601; 400M 6,656), sem melhora
  sustentada. Holdout medido em 30/12/2026 com `--eval-only` em 2 GPUs T4 sobre
  `mix_holdout.txt` (1.370 seqs, 517.757 tokens): loss/token 7,13472 (260M) →
  7,06134 (270M) → 7,01155 (280M) → 6,84047 (400M); ppl 1254,79 → 1166 →
  1109,37 → 934,927 (melhora monotônica, −25,5%), com perdas absolutas ainda
  altas. A geração do checkpoint de 400M nos 3 prompts fixos (50 tokens, BPE
  16k) foi exercitada em 30/12/2026 e continua incoerente: repete o prompt e
  mistura fragmentos de português (inclusive jurídico) com tokens Unicode
  raros/estrangeiros e pontuação quebrada; `Oi Natacha` e `O que você acha`
  repetem o mesmo começo. Qualidade de diálogo não concluída.
- Treino sequencial em CPU (1 thread) atinge 83,0 °C no `Package id 0` (limite
  `high = 85,0 °C`); multi-threading em CPU adiado. O treino pesado usa CUDA/GPU.

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **natacha** (1158 symbols, 2086 relationships, 48 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/natacha/context` | Codebase overview, check index freshness |
| `gitnexus://repo/natacha/clusters` | All functional areas |
| `gitnexus://repo/natacha/processes` | All execution flows |
| `gitnexus://repo/natacha/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
