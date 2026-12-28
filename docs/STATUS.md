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
| Benchmark térmico / paralelismo CPU | Adiado nesta etapa | Treino sequencial (1 thread) atinge 83,0 °C no `Package id 0`; limite `high = 85,0 °C` da máquina. Multi-threading em CPU descartado por ora |
| Fase 7 — SLM (Small Language Model) | Planejada | 10M–50M parâmetros; foco em qualidade de geração |
| Tokenizer BPE 16k (pré-treino) | Concluída | `vocab_16k.json` com `unk=0, bos=1, eos=2, pad=3, user=4, assistant=5`; treinado em amostra de 399,8 MB (Carolina 55% + Madras1 real 45%) |
| Paridade C++ ↔ sentencepiece | Concluída | 99,998% (631.048/631.059 linhas idênticas); NFKC próprio em `src/embeddings/nfkc.hpp` com tabelas geradas |
| Corpus de pré-treino 1,5B tokens | Concluído (dados fora do Git) | `dados/corpus_mix/mix_treino.txt`: 3.964.434 linhas, 846.377.277 palavras, ~1.500.000.000 tokens; boilerplate 1,05%; duplicatas 0,255% |
| Pretokenização em shards uint16 | Concluída | 23 shards (`dados/pretok_16k`, 2,9 GB), 1.507.557.666 tokens em 4.139.239 linhas; manifesto com sha256 do vocab e offsets por linha |
| Loader por shard + retomada | Concluído | `--pretok/--save-dir/--save-every/--keep/--retomar/--state/--seed`; retomada bit-a-bit idêntica ao treino ininterrupto |
| Rotação local de checkpoints | Concluído | Checkpoint a cada 10M tokens, mantém os `--keep 3` últimos `.bin` de ~335 MB (config 512d/8L) |
| Piloto 250M no Kaggle (GPU) | Preparado, não executado | `scripts/treino/kaggle_piloto_250m.sh` compila, roda gates P2–P9 e só então treina |
| Fases 8 a 10 | Planejadas / Longo Prazo | Escala GPU, Sótão Quântico, LLM Completa |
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
