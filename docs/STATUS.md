STATUS — PROJETO NATACHA

Estado real do documento em Dezembro/2026. Este arquivo lista o que está concluído, em andamento e planejado — sem documentar o futuro como se já existisse.

| Item | Status | Observações |
|------|--------|-------------|
| Fase 1 — Word Embeddings (Skip-gram) | Concluída | Corpus v39, 64 dimensões |
| Fase 2 — Neurônio Perceptron | Concluída | Treinamento OR lógico |
| Fase 3 — Escalonamento do Corpus | Concluída | 10,7M tokens, 72.075 palavras |
| Fase 4 — RNN/LSTM + BPTT | Concluída | Perplexidade 884,5 → 176,7 |
| Fase 5 — Self-Attention | Concluída | Attention, MHA, LayerNorm e FeedForward; backward validado por gradiente numérico (erro < 1e-9) |
| Fase 6 — Transformer | Concluída (pipeline) | Modelo completo com embeddings posicionais, cabeça de saída, treino, `--init-pesos` e checkpoints atômicos (`--save-every`); geração ainda incoerente |
| Chat CLI (`chat_cli.cpp` / `natacha_chat`) | Concluída | C++17; leitura direta NATC v1 (`0x4E415443`), BPE v2 (8000 tokens), flags `--pesos/--vocab/--max-tokens/--temp/--top-k/--seed`, banner e validação de entrada |
| Benchmark térmico / paralelismo CPU | Adiado nesta etapa | Treino sequencial (1 thread) atinge 83,0 °C no `Package id 0`; limite `high = 85,0 °C` da máquina. Multi-threading em CPU descartado por ora; treino pesado migrou para CUDA/GPU |
| Fase 7 — SLM (Small Language Model) | Em andamento | Pré-treino 16k (`dim=512`, `layers=8`, `ff=2048`, `max_seq=512`, `heads=1`, ~41,9M parâmetros); piloto em CUDA/Kaggle rodou de 260M a 400M em 2 GPUs (17.260 s), gerando o checkpoint de 400M; holdout medido em 2 GPUs (loss/token 7,13472 → 6,84047; ppl 1254,79 → 934,927 de 260M a 400M), com melhora monotônica; geração do checkpoint de 400M exercitada em 3 prompts fixos e ainda incoerente |
| Tokenizer BPE 16k (pré-treino) | Concluída | `vocab_16k.json` com `unk=0, bos=1, eos=2, pad=3, user=4, assistant=5`; treinado em amostra de 399,8 MB (Carolina 55% + Madras1 real 45%) |
| Paridade C++ ↔ sentencepiece | Concluída | 99,998% (631.048/631.059 linhas idênticas); NFKC próprio em `src/embeddings/nfkc.hpp` com tabelas geradas |
| Corpus de pré-treino 1,5B tokens | Concluído (dados fora do Git) | `dados/corpus_mix/mix_treino.txt`: 3.964.434 linhas, 846.377.277 palavras, ~1.500.000.000 tokens; boilerplate 1,05%; duplicatas 0,255% |
| Pretokenização em shards uint16 | Concluída | 23 shards (`dados/pretok_16k`, 2,9 GB), 1.507.557.666 tokens em 4.139.239 linhas; manifesto com sha256 do vocab e offsets por linha |
| Loader por shard + retomada | Concluído | `--pretok/--save-dir/--save-every/--keep/--retomar/--state/--seed`; retomada bit-a-bit idêntica ao treino ininterrupto em 1 GPU |
| Trainer v2 CUDA (float32/cuBLAS) | Concluído | `src/treino/main_train_cuda_v2.cu`; gates P2–P9 (`--gates-only`, P8 com piso float32 `1e-3`); avaliação holdout na GPU (`--eval-only`, fallback `--eval-cpu`); data parallel 2 GPUs (`--gpus 2`, batch global divisível por 2, al-reduce P2P/host); `estado.json` grava `gpus`. Correções R1–R4 aplicadas em CPU/CUDA (out_proj no dX, GELU pré, biases q/k/v no forward/backward, `lm_head.dW/db`); novo gate CPU de gradiente numérico cobre todos os tensores e gates CUDA P2–P9 usam biases não nulos. Validado no host por gate numérico e overfit em lote fixo (9,688 → 8,319 em 300 épocas, lr 3e-4); reexecução dos gates CUDA pendente de ambiente `nvcc`/GPU. Os checkpoints 260M–400M existentes foram gerados antes dessas correções. Schedule de LR por tokens (`--lr-schedule constante|cosseno`, `--lr-pico`, `--lr-final`, `--warmup-tokens`, `--alvo-tokens`; default constante idêntico ao anterior, retomada recalcula pelo `gtok`) |
| Rotação local de checkpoints | Concluído | Checkpoint a cada 10M tokens, mantém os `--keep 3` últimos `.bin` de ~335 MB (config 512d/8L, NATC v1 de 335.059.080 bytes) |
| Piloto/retomada no Kaggle (GPU) | Sessão 260M→400M executada; holdout medido | `scripts/treino/kaggle_piloto_250m.sh` compila com `nvcc`, roda gates P2–P9 e treina com `GPUS=1|2`, `STATE` explícito e upload HF em loop + varredura final. A retomada oficial de 260M (`ckpt_tok000260001328.bin` + `estado.json`) foi executada até 400M (`MAX_TOKENS=400000000`), com checkpoint de 400M (`ckpt_tok000400002410.bin`) e `final.bin`; rotação local manteve 380M, 390M e 400M. Marcos de 270M–400M no Hugging Face |
| Desempenho em 2 GPUs | Velocidade medida; holdout medido | Blocos de 10M: 1 GPU ~36 min (240M→250M em 2.128 s; 250M→260M ~36 min); 2 GPUs 260M→270M <20 min e 270M→280M 19 min. Sessão completa 260M→400M (140.001.082 tokens): 17.260 s (~4h47m40s; ~20,5 min/10M em média), sem quedas/reinícios no log; all-reduce P2P avg 35,8 ms (max 36,3 ms) em 47.863 passos. Ganho de velocidade ~1,8x (teste isolado 1,75x–1,85x). Partida do primeiro bloco 2 GPUs ~40–43 min; cota Kaggle 30h/semana. Loss de treino do bloco 270M–280M registrada (média ~6,656; faixa 6,621–6,673; 260M–270M ~6,601), sem melhora sustentada. Holdout medido em 2 GPUs (1.370 seqs, 517.757 tokens): loss/token 7,13472 (260M) → 7,06134 (270M) → 7,01155 (280M) → 6,84047 (400M); ppl 1254,79 → 1166 → 1109,37 → 934,927; geração ainda incoerente |
| Fases 8 a 10 | Planejadas / Longo Prazo | Escala maior/MoE, Sótão Quântico, LLM Completa (CUDA e 2 GPUs já em uso antecipado no pré-treino 16k) |
| Fase A — Persona | Documentada, implementação pendente | PERSONALIDADE.md v3.1 |
| Fase C — Félix | Documentado, implementação pendente | FELIX.md v2.2 |
| Fase D — Casa | Documentado, implementação pendente | CASA.md v2.1 |
| Fase E — Integrações / Modo Agente | Especificada no Roadmap, não implementada | INTEGRACOES.md v3.1 |
| Fase E1 — Modo Agente Desenvolvedor | Planejada | Análise de impacto com GitNexus/SonarCloud |
| Fase E2 — Modo Agente Multimodal | Planejada / Longo Prazo | Visão, imagem, vídeo, slides |

## Artefatos de pesos

Os checkpoints `.bin` não são versionados. Ficam em `/home/rodrigo/natacha_artefatos/` e são carregados pelo chat via `--pesos`:

- `fase6_encadeamento_smoke/ft_encadeado.bin` — fine-tune encadeado com `--init-pesos`.
- `fase6_encadeamento_smoke/ft_do_zero.bin` — fine-tune do zero.
- `fase6_pipeline_3_4M/pretreino_geral_1epoca_pesos.bin` — pré-treino intermediário de 1 época.
- `fase6_pretreino_escala/pretreino_gigaverbo_15M.bin` — pré-treino GigaVerbo 15M.
- `fase6_pretreino_escala/pretreino_gigaverbo_50M.bin` — pré-treino GigaVerbo 50M.
- `fase6_pretreino_escala/experimentos/ft_misto30_50M_54k_shuf7.bin` — fine-tune misto sobre a base 50M (`shuf7`).

## Corpus de pré-treino (mix 1,5B)

Fontes: Carolina (wik/leg/jud/uni/soc/pub) 55% + Madras1 real filtrado 45%; `dat` fora e legislativo capado em 20% do orçamento Carolina (usado 11,9%).

- `dados/corpus_mix/mix_treino.txt` — 3.964.434 linhas, 846.377.277 palavras, ~1,5B tokens, linhas empacotadas em ~448 tokens BPE (5,2 GB). SHA-256 `b44b0fa827effc26edcf04680cf5e483f6d9cfdfee0ebf6331b9cc2a2387c93e`.
- `dados/corpus_mix/mix_holdout.txt` — 1.370 linhas, 282.350 palavras, 1,8 MB. **Exceção versionada** no Git (e não ignorada pelo `.gitignore`) para permitir a avaliação reproduzível em `--eval-only`, inclusive no Kaggle. SHA-256 `ed1dc326ccdbc31de3ebb6d17b5efdd9bdca0a5c51dfa7049ca8af3d297d9e85`.
- Auditoria: boilerplate 1,05% (treino) e 0,15% (holdout), limite 5%; duplicatas exatas 0,255% no treino.
- Tokens/palavra medidos por fonte (BPE 16k): 1,71 (madras1) a 1,85 (jud); `<unk>` ≤ 0,071%.
- Os textos de treino e a amostra do tokenizer ficam fora do Git (`.gitignore`); entram apenas metadados, `mix_meta.json`, auditorias, hashes e o `mix_holdout.txt` (exceção congelada de 1,8 MB descrita acima).

### Pretokenização (shards uint16)

- `scripts/treino/pretokenizar.py` converte o mix em shards binários: `shard_NNNNN.tok` (`"NTSH"` + versão + `n_tok` + 32 B do sha256 do vocab + `uint16[]`) e `shard_NNNNN.idx` (`"NTSI"` + versão + `n_lin` + `uint32[n_lin+1]` com offsets).
- `shards_manifest.json` guarda `fonte_sha256`, `vocab_sha256`, `bos/eos`, `max_seq` e a lista de shards com tamanho/hashes. É versionado; `.tok`/`.idx` ficam fora do Git.
- Resultado: 23 shards, 1.507.557.666 tokens, 4.139.239 linhas, 2,9 GB, `max_id=15999`. Linhas com mais de 512 tokens (168.140) são fatiadas em janelas de 510 ids com bos/eos próprios (nada é truncado).
- O trainer valida `sha256(vocab_16k.json)` contra o manifesto e aborta se o vocabulário mudou.
- `max_id=15999` é o emoji 🥉 (não é `<|pad|>`): nenhum id especial vaza para o treino.

### Retomada e checkpoints

- `--save-dir DIR --save-every N --keep 3` grava `ckpt_tok<12 dígitos>.bin` (+ `.json`) e `DIR/estado.json` (época, `pos_global`, `gtok`, `step`, seed, sha do vocab, checkpoint). A rotação apaga os marcos antigos (`.bin`, `.json` e `.state.json`).
- `--retomar` lê `estado.json`, carrega o checkpoint indicado e pula direto para a linha salva, sem decodificar token algum; o shuffle de shards/linhas é reproduzível por `(seed, época)`.
- Verificado: treino contínuo até 41k tokens e treino interrompido em 20k + retomada produzem **o mesmo sha256** de pesos. Para isso o lote é sempre completo — `--max-tokens` é checado só entre lotes.
- `--gates-only` roda P2–P9 (paridade GPU↔Eigen) e sai com 0 sem treinar; exige build CUDA.
- `scripts/treino/subir_marcos_hf.py` envia marcos de tokens (default 270M–400M) para o Hugging Face (token em `HF_TOKEN`, ledger local idempotente, `--loop` para rodar como hook; retorna falha real de upload e o loop tenta de novo).
- `scripts/treino/kaggle_piloto_250m.sh` compila com `nvcc`, roda `--gates-only` e então o piloto com rotação/retomada em `GPUS=1` (default) ou `GPUS=2` (data parallel), `--state` explícito; se `HF_REPO` estiver definido, sobe os marcos em loop e faz varredura final one-shot.
- Retomada oficial no Kaggle: `ckpt_tok000260001328.bin` + `estado.json` de 260M; usar `MAX_TOKENS=400000000` para seguir até 400M.
- Desempenho de velocidade medido por bloco de 10M em `--gpus 2 --batch 8` global (sem mudança nos gates): 240M→250M ~36 min em 1 GPU (2.128 s), 250M→260M ~36 min em 1 GPU, 260M→270M <20 min em 2 GPUs e 270M→280M 19 min em 2 GPUs — ganho de velocidade ~1,8x, batendo com o teste isolado (1,75x–1,85x). O custo de partida do primeiro bloco em 2 GPUs foi ~40–43 min (compilação `nvcc`, gates P2–P9, download/carga do checkpoint).
- Sessão completa 260M→400M (Dezembro/2026, log bruto em `log360_400.txt`, não versionado): 140.001.082 tokens em 17.260 s (~4h47m40s; ~20,5 min/10M; ~8.111 tokens/s), em `--gpus 2`, sem quedas ou reinícios; all-reduce P2P avg 35,8 ms (max 36,3 ms) em 47.863 passos. Checkpoint de 400M (`ckpt_tok000400002410.bin`) e `final.bin` salvos; rotação local com 380M, 390M e 400M. A projeção de ~4h cumpriu-se como ~4h48 para 140M tokens; a cota do Kaggle é de 30h/semana.
- Loss de treino registrada no log (por lote, `batch=8`): bloco 270M–280M com média ~6,656 (faixa 6,621–6,673; último lote 6,673); bloco 260M–270M ~6,601; marcos: 270M 6,621, 280M 6,673, 300M 6,676, 350M 6,660, 400M 6,656. Não houve melhora sustentada e as amostras de geração do fim do log continuam incoerentes. A geração do checkpoint de 400M nos 3 prompts fixos (50 tokens) também segue incoerente: fragmentos de português (inclusive jurídico) misturados a tokens Unicode raros/estrangeiros e pontuação quebrada; `Oi Natacha` e `O que você acha` repetem o mesmo começo de continuação.
- Holdout medido em 30/12/2026 com `--eval-only` em 2 GPUs Tesla T4 sobre `mix_holdout.txt` (1.370 sequências válidas, 517.757 tokens):

| Checkpoint | Loss/token | Perplexidade | Loss/sequência |
|---|---|---|---|
| `ckpt_tok000260001328.bin` (260M) | 7,13472 | 1254,79 | 7,11442 |
| `ckpt_tok000270002149.bin` (270M) | 7,06134 | 1166 | 7,04187 |
| `ckpt_tok000280000570.bin` (280M) | 7,01155 | 1109,37 | 6,99173 |
| `ckpt_tok000400002410.bin` (400M) | 6,84047 | 934,927 | 6,82166 |

  A melhora é monotônica de 260M a 400M (loss/token −0,29425, ~4,1%; perplexidade −25,5%), mas as perdas absolutas ainda são altas (ppl ~935 em 400M) e a geração do checkpoint de 400M continua incoerente; não há conclusão de qualidade de diálogo.

### Tokenizer e paridade

- `dados/embeddings/bpe_16k/`: `bpe_16k.model`, `vocab_16k.json`, `vocab.json`, `merges.txt`, `vocab.meta.json`, `sha256.txt` (versionados); `amostra_tokenizer_16k.txt` (400 MB) fica fora.
- `src/embeddings/nfkc.hpp` reproduz o `nmt_nfkc` do sentencepiece: tabelas `nfkc_tabela.hpp` geradas por `scripts/dados/gerar_nfkc_header.py`, mais `nfkc_overrides.json` (46 exceções) e `nfkc_comp_excl.json` (261 composições não aplicadas).
- Paridade medida em `scripts/treino/validar_bpe_cpp.py`: 99,998% na amostra inteira (11 divergências restantes em texto hebraico/árabe).

## Validações da Fase 6

- `chat_cli.cpp` compila com `g++` 13.3 e pelo alvo CMake `natacha_chat` (`exit 0`).
- Erros de pesos inválidos, ausentes, não-NATC ou com vocabulário incompatível retornam `exit 1`; flags/parâmetros inválidos retornam `exit 2`.
- Entradas de 2000/3000 caracteres, EOF (`Ctrl+D`) e `Ctrl+C` são tratadas; encerramento com `exit 0`.
- A geração foi exercitada com os seis checkpoints acima (`exit 0`). As saídas continuam incoerentes; não há conclusão de qualidade de diálogo.
- O paralelismo multi-thread em CPU foi encerrado nesta etapa devido ao teto térmico observado.

**Nota:** Este STATUS.md reflete o estado real do repositório. Documentos canônicos podem conter visões de longo prazo, mas apenas o acima é o estado de implementação real.
