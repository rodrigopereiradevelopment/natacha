# AGENTS.md — Contexto para IAs

## Visão Geral
Projeto de pesquisa em C++17 que implementa redes neurais do zero. O estado
atual vai até a **Fase 6 como pipeline**: Transformer com embeddings
posicionais, cabeça de saída, treino, checkpoints NATC v1 e chat de terminal
com BPE v2. A qualidade de geração ainda é limitada (escopo da Fase 7).

## Estrutura
```
natacha/
├── include/natacha/        # Headers públicos
├── src/core/               # Neurônio, MLP
├── src/embeddings/         # Word2Vec, tokenizer, BPE e main_train_eigen
├── src/rnn/                # LSTM/RNN
├── src/attention/          # Attention, MHA, LayerNorm, FeedForward, Block
├── src/attention_eigen/    # Atenção 2D em Eigen
├── tests/                  # Testes unitários
├── docs/                   # Documentação canônica
├── chat_cli.cpp            # Chat de terminal (NATC v1 + BPE v2)
├── CMakeLists.txt          # Build
└── third_party/            # Libs externas
```

## Comandos
```bash
cmake -B build -S .                         # Configurar
cmake --build build                         # Compilar
cmake --build build --target natacha_chat   # Só o chat
./build/natacha_chat --help                 # Ajuda do chat
ctest --test-dir build                      # Rodar testes
```

Compilação direta do chat (testada com g++ 13.3):
```bash
g++ -std=c++17 -O3 -I. -I./src/embeddings -I/usr/include/eigen3 \
    chat_cli.cpp -o chat_cli -lpthread
```

Treino do Transformer:
```bash
g++ -std=c++17 -O3 -I./src/embeddings -I./src/attention_eigen \
    -I/usr/include/eigen3 src/embeddings/main_train_eigen.cpp \
    src/attention_eigen/attention_eigen.cpp -o main_train_eigen -lpthread

./main_train_eigen --treino dados/embeddings/treino_final.txt \
    --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
    --epochs 1 --batch 32 --lr 3e-4 --max-tokens 100000 \
    --save-pesos dados/embeddings/output_pesos.json
```

Pré-treino 16k com shards (trainer v2, CUDA):
```bash
# 1. pretokenizar o mix em shards uint16 + manifesto (uma vez)
python3 scripts/treino/pretokenizar.py \
    --entrada dados/corpus_mix/mix_treino.txt --saida-dir dados/pretok_16k \
    --vocab dados/embeddings/bpe_16k/vocab_16k.json \
    --model dados/embeddings/bpe_16k/bpe_16k.model \
    --max-seq 512 --tokens-por-shard 67108864

# 2. smoke host (sem CUDA) com config pequena ou exata
g++ -std=c++17 -O2 -x c++ -I./src/embeddings -I./src/attention_eigen \
    -I./src/treino -I/usr/include/eigen3 src/treino/main_train_cuda_v2.cu \
    src/attention_eigen/attention_eigen.cpp -o /tmp/trainer_v2 -lpthread
/tmp/trainer_v2 --pretok dados/pretok_16k \
    --vocab dados/embeddings/bpe_16k/vocab_16k.json \
    --dim 512 --layers 8 --ff 2048 --max-seq 512 --heads 1 \
    --batch 8 --lr 3e-4 --max-tokens 2000000 \
    --save-dir ckpts --save-every 10000000 --keep 3

# 3. retomar de onde parou
/tmp/trainer_v2 --pretok dados/pretok_16k ... --save-dir ckpts --retomar

# 4. marcos no Hugging Face (25M/50M) e piloto no Kaggle
python3 scripts/treino/subir_marcos_hf.py --save-dir ckpts \
    --repo-id usuario/natacha-16k --marcos 25000000,50000000 --loop 600
bash scripts/treino/kaggle_piloto_250m.sh   # gate P2-P9 antes do piloto
```

## Estado atual (Dezembro/2026)
- Fase 5 concluída (Self-Attention/MHA/LayerNorm/FeedForward com backward validado).
- Fase 6 fechada como pipeline: modelo completo, treino, `--init-pesos`,
  `--save-every` com checkpoints atômicos e inferência.
- Formato NATC v1: `magic 0x4E415443`, `version 1`, `vocab=8000`, `dim=256`,
  `layers=4`, `max_seq=128`, `ff=1024`, `58.371.176` bytes.
- Config de pré-treino (BPE 16k, `dim=512`, `layers=8`, `max_seq=512`,
  `ff=2048`, H=1, ~41,9M parâmetros): NATC v1 grava `335.059.080` bytes por
  checkpoint (o formato continua em `double`).
- O `chat_cli` aceita as duas convenções de especiais: `<unk>/<s>/</s>/<pad>`
  (BPE v2) e `<|unk|>/<|bos|>/<|eos|>/<|pad|>` (BPE 16k).
- Chat: lê o `.bin` diretamente (sem `output_pesos.json.json`), usa
  `holdout/fase6/bpe_v2/vocab.json`, flags `--pesos/--vocab/--max-tokens/--temp/--top-k/--seed`,
  comandos `ajuda/sair/limpar/temperatura/debug`, limite de 2048 chars por linha
  e histórico de 4096 tokens.
- Geração ainda incoerente; não tratar como qualidade de diálogo.
- Corpus mix pronto em shards uint16 (`dados/pretok_16k`, 23 shards,
  `1.507.557.666` tokens, `4.139.239` linhas, 2,9 GB); manifesto com
  `vocab_sha256` e offsets por linha. O trainer valida o sha256 do vocab.
- O trainer v2 aceita `--pretok/--shards-dir` (loader por shard com shuffle e
  retomada), `--save-dir/--save-every/--keep` (rotação dos 3 últimos de 335 MB),
  `--retomar/--state/--seed` e `--gates-only`. A retomada é bit-a-bit idêntica
  ao treino ininterrupto (lote sempre completo).
- Marcos de 25M/50M vão para o Hugging Face via
  `scripts/treino/subir_marcos_hf.py`; o piloto de 250M no Kaggle roda por
  `scripts/treino/kaggle_piloto_250m.sh`, que roda P2–P9 antes de treinar.
- Treino é sequencial (1 thread) e atinge **83,0 °C** no `Package id 0`
  (`high = 85,0 °C`). Multi-threading em CPU foi adiado nesta etapa.
- Checkpoints `.bin` ficam fora do Git em `/home/rodrigo/natacha_artefatos/`
  (ex.: `fase6_encadeamento_smoke/ft_encadeado.bin`,
  `fase6_pretreino_escala/pretreino_gigaverbo_15M.bin`).

## Convenções
- Padrão atual do build: C++17.
- Namespace: `natacha`
- Headers: `.hpp` (pragma once)
- Implementações: `.cpp`
- Testes: `test_*.cpp`
- Não versionar `.bin` grandes nem corpora derivados.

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
