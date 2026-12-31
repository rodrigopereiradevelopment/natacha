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
├── src/treino/             # Trainer v2 CUDA (main_train_cuda_v2.cu)
├── scripts/treino/         # pretokenizar.py, Kaggle, marcos HF, DP test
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

# 4. gates P2-P9 e avaliação holdout na GPU (fallback --eval-cpu)
/tmp/trainer_v2 --pretok dados/pretok_16k \
    --vocab dados/embeddings/bpe_16k/vocab_16k.json \
    --dim 512 --layers 8 --ff 2048 --max-seq 512 --heads 1 \
    --gpus 2 --batch 8 --lr 3e-4 --gates-only
/tmp/trainer_v2 --eval-only --pesos ckpts/ckpt_tok000270000000.bin \
    --vocab dados/embeddings/bpe_16k/vocab_16k.json \
    --holdout dados/corpus_mix/mix_holdout.txt

# 5. marcos no Hugging Face (270M-400M) e piloto/retomada no Kaggle
python3 scripts/treino/subir_marcos_hf.py --save-dir ckpts \
    --repo-id usuario/natacha-16k \
    --marcos 270000000,280000000,290000000,300000000,325000000,350000000,375000000,400000000 \
    --loop 600
PRETOK_DIR=/kaggle/input/natacha-pretok-16k GPUS=2 MAX_TOKENS=400000000 \
    HF_REPO=usuario/natacha-16k HF_TOKEN=hf_... \
    bash scripts/treino/kaggle_piloto_250m.sh   # gate P2-P9 antes de treinar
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
  `--retomar/--state/--seed`, `--gpus 1|2`, `--gates-only` e `--eval-only`
  (`--eval-cpu` força fallback). A retomada é bit-a-bit idêntica ao treino
  ininterrupto em 1 GPU (lote sempre completo); 2→1 GPU fica na tolerância
  float32. O P8 usa piso float32 de `1e-3`; tolerâncias estritas são diagnóstico.
- `--gpus 2` é data parallel: `--batch` é global (8 no piloto, 4 por GPU;
  divisível por 2), all-reduce do pool de gradientes via P2P ou host, um
  `sgd_step` por lote global. `estado.json` grava `gpus`. Teste isolado em
  `scripts/treino/test_dp_1v2.sh`.
- Treinador v2 corrigido (Dezembro/2026) para R1–R4 em CPU e CUDA: R1 `d_ctx =
  d_res1 * Wo` antes da atenção; R2 GELU backward sobre o valor pré-GELU; R3
  biases q/k/v aplicados no forward e acumulados (`dbq/dbk/dbv`) no backward,
  mantendo o formato NATC v1; R4 `lm_head.dW/db` acumulados no backward e
  aplicados pelo SGD. Novo gate `cpu_verify_grad_numerico()` cobre todos os
  tensores (inclusive q/k/v W+b, out_proj, fc1/fc2, LN e lm_head); gates CUDA
  P2–P9 agora perturbam biases Linear para valores não nulos antes de rodar.
  Validado no host: gate numérico OK (`max_abs=0.0018`) e overfit em lote fixo
  (8 seqs, 2L/64d/ff128/seq16, lr 3e-4, seed 42) caiu 9,688 → 8,319 em 300
  épocas (antes: platô). A execução dos gates CUDA P2–P9 com `nvcc`/GPU ainda
  deve ser feita em ambiente CUDA; os checkpoints 260M–400M existentes foram
  treinados antes dessas correções.
- Fase 7 **em andamento**: pré-treino 16k rodou no Kaggle de 260M
  (`ckpt_tok000260001328.bin` + `estado.json`) até 400M em 2 GPUs, em 17.260 s
  (~4h47m40s; 140.001.082 tokens; ~20,5 min/10M em média), sem quedas/reinícios
  no log; checkpoint de 400M (`ckpt_tok000400002410.bin`) e `final.bin` salvos,
  rotação local com 380M/390M/400M e marcos 270M–400M no Hugging Face. Log bruto
  em `log360_400.txt` (não versionado). Velocidade medida (10M/bloco): 1 GPU
  ~36 min (240M→250M em 2.128 s; 250M→260M ~36 min); 2 GPUs <20 min em
  260M→270M e 19 min em 270M→280M (~1,8x; teste isolado 1,75x–1,85x). Primeiro
  bloco 2 GPUs tem ~40–43 min de partida;
  all-reduce P2P avg 35,8 ms (max 36,3 ms) em 47.863 passos (cota Kaggle
  30h/semana). Loss de treino por lote registrada: bloco 270M–280M média ~6,656
  (faixa 6,621–6,673; 260M–270M ~6,601; 400M 6,656), sem melhora sustentada;
  geração ainda incoerente. Holdout medido em 30/12/2026 com `--eval-only` em
  2 GPUs T4 sobre `mix_holdout.txt` (1.370 seqs, 517.757 tokens): loss/token
  7,13472 (260M) → 7,06134 (270M) → 7,01155 (280M) → 6,84047 (400M); ppl
  1254,79 → 1166 → 1109,37 → 934,927 (melhora monotônica, −25,5%). Perdas
  absolutas ainda altas e geração incoerente. A geração do checkpoint de 400M
  nos 3 prompts fixos (50 tokens, BPE 16k) foi exercitada em 30/12/2026:
  repete o prompt e mistura fragmentos de português (inclusive jurídico) com
  tokens Unicode raros/estrangeiros (coreano, japonês, chinês, tibetano,
  cingalês, georgiano, cuneiforme, emoji) e pontuação quebrada; `Oi Natacha` e
  `O que você acha` repetem o mesmo começo. Não declarar qualidade de diálogo
  alcançada.
- Marcos de 270M–400M vão para o Hugging Face via
  `scripts/treino/subir_marcos_hf.py`; o piloto/retomada no Kaggle roda por
  `scripts/treino/kaggle_piloto_250m.sh` (`GPUS=1|2`, `STATE` explícito, gates
  P2–P9 antes de treinar e hook de upload em loop + varredura final).
- Treino em CPU (`main_train_eigen`) é sequencial (1 thread) e atinge
  **83,0 °C** no `Package id 0` (`high = 85,0 °C`); multi-threading em CPU foi
  adiado. O treino pesado da Fase 7 usa CUDA float32/cuBLAS na GPU.
- Checkpoints `.bin` ficam fora do Git em `/home/rodrigo/natacha_artefatos/`
  (ex.: `fase6_encadeamento_smoke/ft_encadeado.bin`,
  `fase6_pretreino_escala/pretreino_gigaverbo_15M.bin`).

## Pendências imediatas (31/12/2026 — ler antes de começar)

1. **Teste do schedule em GPU:** rodar o overfit de 300 épocas no caminho CUDA
   com `--lr-schedule constante` (lote de 8, `2L/64d/ff128/seq16`, `lr=3e-4`,
   `seed=42`, `--gpus 1`). Critério: fechar em 8,319 na época 300, igual ao
   host e à GPU de ontem.
2. **Decisão de treino (Rodrigo decide com o OpenCode, não o OpenCode sozinho):**
   pico de LR, `lr-final` correspondente, alvo de tokens (1,5B como referência)
   e `--warmup-tokens` entre 1% e 3% do alvo. Não escolher nada sozinho.
3. **Docs:** registrar que os checkpoints 260M–400M foram treinados com o
   `lm_head` congelado e não servem de ponto de partida; a curva de holdout
   deles fica só como referência do código antigo.
4. **Limpeza no HF (só depois da confirmação do Rodrigo):** manter o
   `ckpt_tok000400002410.bin` com `.json`, e os intermediários só saem depois
   que ele disser.

Primeiro passo de amanhã: teste em GPU. Quando sair, mandar a última linha do
log; depois fechar pico e alvo juntos antes de iniciar o treino do zero.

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
