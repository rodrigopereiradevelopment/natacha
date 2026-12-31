# Experimentos — Natacha

Registro histórico de experimentos, validações e decisões técnicas. As seções
originais foram preservadas; o fechamento da Fase 6 e o chat NATC v1 estão na
seção final.

---

## 2. `docs/requisitos/data_licenses.md`

```markdown
# Licenças de Dados

Este documento descreve a origem e a licença de cada componente do corpus da Natacha.

## Componentes do corpus

| Componente | Origem | Licença | Uso comercial |
|---|---|---|---|
| `dados/embeddings/original/corpus_natacha_220k.txt` | Rodrigo Pereira (autoral) | CC BY-SA 4.0 | Requer autorização |
| `natacha_corpus_ponte.txt` | Gerado por IA (Kimi, Grok, Qwen, Nemotron) | Uso acadêmico | Requer regeneração com modelo open-weight |
| `corpus_etapa1_wikipedia_v3.txt` | Wikimedia (dump 20231101.pt) | CC BY-SA 3.0 | Permitido com atribuição |
| Embeddings treinados | Derivados dos corpora acima | Mesma dos corpora | Requer revisão |

## Detalhes

### Corpus Natacha (autoral)
Textos escritos por Rodrigo Pereira ou gerados com edição humana significativa. É o núcleo da personalidade da Natacha.

### Corpus ponte
Gerado por LLMs em conversas com Rodrigo Pereira. Os termos de uso dos provedores (Kimi, Grok, Qwen) permitem uso acadêmico dos outputs. Para uso comercial, o corpus deve ser regenerado com modelos open-weight (Qwen 2.5 Apache 2.0, Llama 3 Community License, Mistral Apache 2.0).

### Wikipédia curada
Extraída do dump oficial em português, filtrada por relevância de vocabulário e com acentos removidos. Licença CC BY-SA 3.0, que exige atribuição e compartilhamento sob a mesma licença.

## Nota sobre uso do repositório

O **código** está sob licença MIT. O **corpus** tem licenças específicas por componente, conforme a tabela acima.

Se você clonar este repositório para fins acadêmicos, está tudo certo. Para uso comercial do corpus, consulte as licenças individuais e, quando aplicável, obtenha autorização.
```

---

## Histórico selecionado de embeddings (v21–v27)

Registro mantido para fins acadêmicos e para o TCC. O README apresenta apenas os resultados atuais da versão v39.

| Versão | Corpus/configuração | Dimensão | natacha ↔ casa |
|---|---|---|---|
| v21 | 220 mil tokens do núcleo Natacha | 32 | 0.31 |
| v22 | 315 mil tokens + corpus externo | 32 | 0.31 |
| v23D | 440 mil tokens duplicados | 32 | 0.30 |
| v24 | Corpus com problemas de qualidade | 64 | 0.31 |
| v25 | Corpus limpo | 64 | 0.31 |
| v26 | Sem conteúdo do Grok | 64 | 0.29 |
| v27 | Kimi + Grok | 64 | 0.419 |

---

## Validação do Mecanismo de Encadeamento (`--init-pesos`) — Teste de Pipeline (Fase 6)

O mecanismo de encadeamento (`--init-pesos`) foi validado com teste de pipeline: a carga reduziu a perda média inicial do fine-tune de **9,014** para **7,578** em **54.475 tokens** (`1` época), e reduziu a perda média por token no `holdout_persona.txt` (`155` sequências / `5.995` tokens) de **8,93720** para **7,48499**. **Não se trata de medida de qualidade de diálogo.**

### Artefatos e hashes (SHA-256)
- Arquitetura: `vocab=8000`, `dim=256`, `layers=4`, `heads=1` (`attention_eigen` single-head), `max_seq=128`, formato NATC v1 (`58.371.176` bytes).
- Binário testado: `/tmp/opencode/main_train_eigen_init_pesos` (`src/embeddings/main_train_eigen.cpp`).
- Vocabulário: `dados/embeddings/holdout/fase6/bpe_v2/vocab.json` (`147.745` bytes).
- Pré-treino intermediário (`3.387.595` tokens, teste de pipeline): `/home/rodrigo/natacha_artefatos/fase6_pipeline_3_4M/pretreino_geral_1epoca_pesos.bin` — SHA-256 `ab886afa4b30d4618b77d2e937165623247c07979bb62d63f8faa3b15adb97a4` (inalterado após o encadeamento).
- Corpus de fine-tune (`1.380` sequências / `54.475` tokens): `dados/embeddings/fase6_datasets/finetune_fase6.txt` — SHA-256 `548f1a1cbd6ddd4e358e99b382c0d262f7fb173cbb1fd71e88c06191c8d6604f`.
- Artefatos em `/home/rodrigo/natacha_artefatos/fase6_encadeamento_smoke/`:
  - `ft_do_zero.bin`: `8b2013f5df5bd95e1a6dce9b97bc6f6fa9b5c903ce443a2a8199e08f9d1ff8bf`
  - `ft_encadeado.bin`: `e80de07bb2c1d29a552913638f69cbf0900a8e979c6395c6d557a0ee5b6db3b2`
  - `ft_do_zero.bin.json` / `ft_encadeado.bin.json`: `144957691c2f4e798b1ff47fc58bf6f90852e0296c73c08e81f2d66d718278df`
  - `holdout_persona.txt` (`155` sequências, `309` linhas, `3.902` palavras, `5.995` tokens avaliados, `0` sobreposição textual e de IDs): `f2d69d9c3d10010a84f9abaee1b197f2f449da151ee318820a988de0f4c812`
  - `holdout_persona_map.jsonl`: `afb9dbaec03861465e2d58a0ff03299f88286e5ed914555b6f926c64aa7f2e0b`

### Comandos executados
```bash
# Run A (do zero)
/tmp/opencode/main_train_eigen_init_pesos --treino dados/embeddings/fase6_datasets/finetune_fase6.txt \
  --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json --epochs 1 --batch 32 --lr 3e-4 --max-seq 128 --max-tokens 60000 \
  --save-pesos /tmp/opencode/ft_do_zero.bin > /tmp/opencode/ft_do_zero.log 2>&1

# Run B (encadeado com --init-pesos)
/tmp/opencode/main_train_eigen_init_pesos --treino dados/embeddings/fase6_datasets/finetune_fase6.txt \
  --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json --epochs 1 --batch 32 --lr 3e-4 --max-seq 128 --max-tokens 60000 \
  --init-pesos /home/rodrigo/natacha_artefatos/fase6_pipeline_3_4M/pretreino_geral_1epoca_pesos.bin \
  --save-pesos /tmp/opencode/ft_encadeado.bin > /tmp/opencode/ft_encadeado.log 2>&1

# Avaliação --eval-only no holdout_persona.txt
/tmp/opencode/main_train_eigen_init_pesos \
  --eval-only \
  --pesos <CAMINHO_DO_BIN> \
  --vocab /home/rodrigo/natacha/dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
  --holdout /home/rodrigo/natacha_artefatos/fase6_encadeamento_smoke/holdout_persona.txt \
  --max-seq 128
```

### Resultados medidos no `holdout_persona.txt` (`5.995` tokens)

| Modelo | SHA-256 do `.bin` | Loss treino (`tok=3669` -> `54475`) | Loss/token (`holdout_persona.txt`) | Perplexidade |
| --- | --- | --- | --- | --- |
| Pré-treino intermediário | `ab886afa4b30d4618b77d2e937165623247c07979bb62d63f8faa3b15adb97a4` | — | `7,68134` | `2.167,53` |
| `ft_do_zero` | `8b2013f5df5bd95e1a6dce9b97bc6f6fa9b5c903ce443a2a8199e08f9d1ff8bf` | `9,014` -> `8,959` | `8,93720` | `7.609,87` |
| `ft_encadeado` | `e80de07bb2c1d29a552913638f69cbf0900a8e979c6395c6d557a0ee5b6db3b2` | `7,578` -> `7,433` | `7,48499` | `1.781,11` |

---

## Fechamento da Fase 6 — NATC v1, checkpoints e chat (Dezembro/2026)

Esta seção registra o fechamento das validações da Fase 6: persistência binária
NATC v1, checkpoints periódicos atômicos, tokenização BPE v2 e o chat de
terminal. O pipeline está fechado; a qualidade de diálogo continua limitada e
é escopo da Fase 7.

### Formato e arquitetura

- Formato: NATC v1, `magic = 0x4E415443` (`NATC`), `version = 1`.
- Arquitetura registrada: `vocab=8000`, `dim=256`, `layers=4`, `max_seq=128`,
  `ff=1024`, `58.371.176` bytes.
- Vocabulário: `dados/embeddings/holdout/fase6/bpe_v2/vocab.json`
  (`147.745` bytes, 8000 tokens).
- Especiais: `<unk>=0`, `<s>=1`, `</s>=2`, `<pad>=3`; `▁` é sufixo de fim de
  palavra.
- O chat lê o cabeçalho e as dimensões diretamente do `.bin`, sem
  `output_pesos.json.json`.

### Checkpoints (`--save-every`)

Validações executadas em `src/embeddings/main_train_eigen.cpp`:

- Parser aceita inteiro `>= 0`; `0`/ausente mantém o salvamento apenas no final.
- `--save-every` sem `--save-pesos` em treino retorna `exit 2`.
- `--save-every` em `--eval-only` é ignorado com aviso.
- Checkpoints periódicos gravam `.bin` e `.json`; o `.bin` é renomeado antes do
  `.json`.
- Falha de escrita e falha no salvamento final retornam `exit 1`.
- Falha induzida no segundo rename retornou `exit 1` e não deixou arquivos
  `.tmp.*` no diretório.

### Compilação do chat

| Comando | Resultado |
|---|---|
| `g++ -std=c++17 -O3 -I. -I./src/embeddings -I/usr/include/eigen3 chat_cli.cpp -o chat_cli -lpthread` (g++ 13.3) | `exit 0` |
| `cmake --build build --target natacha_chat` (CMake 3.28) | `exit 0` |

### Testes de borda

| Caso | Resultado observado |
|---|---|
| `--help` | `exit 0` |
| Opção desconhecida ou `--temp 9` | `exit 2` |
| Pesos ausente, truncado, não-NATC ou com cabeçalho absurdo | `exit 1` |
| Vocabulário incompatível ou sem `<unk>/<s>/</s>/<pad>` | `exit 1` |
| Linha de 2000 caracteres (sem `\n` final) | processada; `exit 0` |
| Linha de 3000 caracteres | aviso de limite de 2048; `exit 0` |
| EOF (`Ctrl+D`) | despedida; `exit 0` |
| `Ctrl+C` durante a espera de entrada | despedida; `exit 0` |

### Geração com artefatos da Fase 6

Comando base:

```bash
./build/natacha_chat --pesos <ARTEFATO.bin> \
  --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
  --max-tokens 3 --top-k 20 --temp 0.8 --seed 7
```

| Artefato | `exit` | Tokens gerados | Leitura |
|---|---|---|---|
| `fase6_encadeamento_smoke/ft_encadeado.bin` | 0 | 3 | carregou e gerou; saída incoerente |
| `fase6_encadeamento_smoke/ft_do_zero.bin` | 0 | 3 | carregou e gerou; saída incoerente |
| `fase6_pipeline_3_4M/pretreino_geral_1epoca_pesos.bin` | 0 | 3 | carregou e gerou; saída incoerente |
| `fase6_pretreino_escala/pretreino_gigaverbo_15M.bin` | 0 | 3 | carregou e gerou; saída incoerente |
| `fase6_pretreino_escala/pretreino_gigaverbo_50M.bin` | 0 | 3 | carregou e gerou; saída incoerente |
| `fase6_pretreino_escala/experimentos/ft_misto30_50M_54k_shuf7.bin` | 0 | 3 | carregou e gerou; saída incoerente |

Exemplo de saída registrada com `ft_encadeado.bin` (`--max-tokens 4`,
`--top-k 20`, `--temp 0.8`, `--seed 7`): `e de Confira de`
(`prompt_tokens=3`, `gerados=4`). O exemplo serve para comprovar o fluxo de
geração, não a qualidade do texto.

Todos os `.bin` acima ficam fora do Git, em `/home/rodrigo/natacha_artefatos/`.

### Benchmark térmico e decisão sobre paralelismo

- O `main_train_eigen` executa o treino de forma sequencial (1 thread).
- Benchmark registrado: **83,0 °C** no `Package id 0`, próximo do limite
  `high = 85,0 °C` da máquina.
- Decisão: o paralelismo multi-thread em CPU foi **descartado/adiado nesta
  etapa**, em favor do fluxo de inferência via terminal (`chat_cli` /
  `natacha_chat`). O teto térmico observado não justifica arriscar o hardware
  para ganhar paralelismo nesta fase.

---

## Pré-treino 16k em CUDA — corpus, shards, data parallel e resultados até 400M (Dezembro/2026)

Esta seção registra a Fase 7: o pré-treino do núcleo de ~41,9M parâmetros em
CUDA, com corpus de ~1,5B tokens em shards uint16. O pipeline está operacional,
a sessão de 260M→400M terminou e o holdout de 260M/270M/280M/400M foi medido;
a qualidade de geração **não** está concluída (amostras ainda incoerentes).

### Tokenizer BPE 16k e corpus

- `dados/embeddings/bpe_16k/vocab_16k.json`: 16.000 tokens; especiais
  `<|unk|>=0`, `<|bos|>=1`, `<|eos|>=2`, `<|pad|>=3`, `<|user|>=4`,
  `<|assistant|>=5`; marcador `▁` como sufixo de fim de palavra.
- Treinado em amostra de 399,8 MB (Carolina 55% + Madras1 real 45%).
- Paridade C++ ↔ SentencePiece: 99,998% (631.048/631.059 linhas idênticas),
  com NFKC próprio em `src/embeddings/nfkc.hpp` (tabelas geradas por
  `scripts/dados/gerar_nfkc_header.py`, 46 overrides e 261 composições não
  aplicadas).
- Corpus mix: `dados/corpus_mix/mix_treino.txt` com 3.964.434 linhas,
  846.377.277 palavras e ~1,5B tokens (Carolina 55% + Madras1 45%).
- Holdout congelado e versionado: `dados/corpus_mix/mix_holdout.txt` (1.370
  linhas, 282.350 palavras, 1,8 MB; SHA-256
  `ed1dc326ccdbc31de3ebb6d17b5efdd9bdca0a5c51dfa7049ca8af3d297d9e85`).
- Auditoria: boilerplate 1,05% (treino) e 0,15% (holdout), duplicatas exatas
  0,255% no treino.

### Pretokenização em shards uint16

- `scripts/treino/pretokenizar.py` gerou 23 shards em `dados/pretok_16k`
  (2,9 GB): 1.507.557.666 tokens em 4.139.239 linhas; `max_id=15999` (emoji 🥉,
  não `<|pad|>`), sem ids especiais vazando no treino.
- Formato `shard_NNNNN.tok` (`NTSH`, versão, `n_tok`, 32 B do sha256 do vocab,
  `uint16[]`) e `.idx` (`NTSI`, versão, `n_lin`, offsets); manifesto com
  `vocab_sha256`, `bos/eos`, `max_seq`, totais e hashes por shard.
- O trainer valida `sha256(vocab_16k.json)` contra o manifesto e aborta se o
  vocabulário mudou. Linhas com mais de 512 tokens são fatiadas em janelas de
  510 ids com bos/eos próprios (nada é truncado).

### Configuração do treino

- `src/treino/main_train_cuda_v2.cu`: CUDA float32 com cuBLAS e fallback host.
- Config exata do piloto: `--pretok dados/pretok_16k --vocab
  dados/embeddings/bpe_16k/vocab_16k.json --dim 512 --layers 8 --ff 2048
  --max-seq 512 --heads 1 --batch 8 --lr 3e-4 --seed 42 --gpus 2`, sem
  alteração dos gates P2–P9.
- Checkpoint NATC v1: `335.059.080` bytes (formato ainda em `double`).
- `--save-dir ckpts --save-every 10000000 --keep 3` grava
  `ckpt_tok<12 dígitos>.bin` (+ `.json`) e `estado.json`; `--retomar` reposiciona
  o cursor sem decodificar tokens (bit-a-bit em 1 GPU).
- Gates P2–P9 (`--gates-only`): paridade GPU ↔ Eigen; P8 (acumulação) com piso
  float32 de `1e-3` (tolerâncias estritas `1e-6/1e-5/1e-5` apenas diagnóstico).
  O gate CPU `cpu_verify_grad_numerico()` roda antes (diferença central em todos
  os tensores) e cobre `lm_head`, atenção com biases q/k/v, `out_proj`, GELU
  pré e LayerNorm; os gates CUDA usam biases `Linear` não nulos durante P2–P9.
- Correções R1–R4 no trainer CPU/CUDA: `d_ctx` passa por `out_proj.W`; GELU
  backward sobre o valor pré-GELU; biases q/k/v no forward e no backward;
  `lm_head.dW/db` no backward/SGD. Validação host: overfit em 8 sequências
  (2L/64d/ff128/seq16, lr 3e-4, seed 42) caiu 9,688 → 8,319 em 300 épocas
  (antes ficava em platô). Os checkpoints 260M–400M existentes foram treinados
  antes dessas correções; os gates CUDA P2–P9 precisam ser reexecutados com
  `nvcc`/GPU.
- Avaliação holdout na GPU: `--eval-only --pesos <ckpt> --holdout
  dados/corpus_mix/mix_holdout.txt`, até 2 GPUs, com fallback `--eval-cpu`.

### Data parallel em 2 GPUs — medições

O modo `--gpus 2` usa `--batch 8` como lote **global** (4 sequências por GPU,
sem dobrar o batch), replica modelo/gradientes, faz all-reduce do pool de
gradientes via `cudaMemcpyPeerAsync` (P2P) ou staging pinned no host e aplica
um único `sgd_step` por lote global. `estado.json` grava `gpus=2`; retomar 2→1
GPU mantém contadores e fica dentro da tolerância float32. Teste comparativo
isolado em `scripts/treino/test_dp_1v2.sh` + `scripts/treino/comparar_natc.py`:
ganho de velocidade de **1,75x–1,85x**.

Tempos medidos (relógio, por bloco de 10M tokens):

| Bloco | Modo | Tempo |
|---|---|---|
| 240M → 250M | 1 GPU | ~36 min (2.128 s, linha `Epoch 1 ... 2128s`) |
| 250M → 260M | 1 GPU | ~36 min |
| 260M → 270M | 2 GPUs (`--gpus 2`) | menos de 20 min |
| 270M → 280M | 2 GPUs | 19 min |
| 260M → 400M (140M tokens) | 2 GPUs | 17.260 s (~4h47m40s; ~20,5 min/10M em média) |

Ganho de velocidade medido: **~1,8x**, compatível com o teste isolado. Custo de
partida do primeiro bloco em 2 GPUs:
~40–43 min (compilação `nvcc`, gates P2–P9, download do checkpoint e
carregamento dos pesos); fica separado do ritmo normal porque não se repete a
cada bloco.

**Sessão completa medida (não é mais projeção):** na sessão de 28–29/12/2026,
a retomada de `ckpt_tok000260001328.bin` + `estado.json` (260M) rodou até 400M
com `MAX_TOKENS=400000000`, cobrindo 140.001.082 tokens em 17.260 s
(~4h47m40s; ~8.111 tokens/s; ~20,5 min/10M), sem quedas ou reinícios no log.
O all-reduce em P2P teve média de 35,8 ms (máximo 36,3 ms) em 47.863 passos.
O checkpoint de 400M (`ckpt_tok000400002410.bin`) e `final.bin` foram salvos;
a rotação local (`--keep 3`) manteve 380M, 390M e 400M. A cota do Kaggle é de
30h por semana. Os marcos
`270000000,280000000,290000000,300000000,325000000,350000000,375000000,400000000`
são enviados ao Hugging Face por `scripts/treino/subir_marcos_hf.py`
(ledger local idempotente; hook em loop no script do Kaggle + varredura final).
O log bruto da sessão está em `log360_400.txt` (não versionado).

### Qualidade: loss de treino e holdout medidos, geração ainda incoerente

O ganho de velocidade não é, por si só, ganho de qualidade. O log trouxe a loss
de treino por lote (`batch=8`):

| Bloco / marco | Loss de treino registrada |
|---|---|
| 260M → 270M | média ~6,601 (faixa 6,580–6,664) |
| 270M → 280M | média ~6,656 (faixa 6,621–6,673; último lote 6,673) |
| 280M → 290M | média ~6,677 (faixa 6,673–6,679) |
| 270M (marco) | 6,621 |
| 280M (marco) | 6,673 |
| 300M (marco) | 6,676 |
| 350M (marco) | 6,660 |
| 400M (marco) | 6,656 |

Não houve melhora sustentada nessa loss de treino (que subiu por volta de
271M–280M e ficou em torno de 6,65–6,68 até 400M), e as amostras de geração do
fim do log continuam incoerentes.

O **holdout congelado** (`dados/corpus_mix/mix_holdout.txt`, 1.370 sequências
válidas, 517.757 tokens) foi avaliado em 30/12/2026 com `--eval-only` em 2 GPUs
Tesla T4 (modo GPU, 2 GPUs usadas):

| Checkpoint | Loss/token | Perplexidade | Loss/sequência |
|---|---|---|---|
| `ckpt_tok000260001328.bin` (260M) | 7,13472 | 1254,79 | 7,11442 |
| `ckpt_tok000270002149.bin` (270M) | 7,06134 | 1166 | 7,04187 |
| `ckpt_tok000280000570.bin` (280M) | 7,01155 | 1109,37 | 6,99173 |
| `ckpt_tok000400002410.bin` (400M) | 6,84047 | 934,927 | 6,82166 |

A melhora é monotônica de 260M a 400M: a loss/token cai 0,29425 (~4,1%) e a
perplexidade cai ~25,5%. Ainda assim, as perdas absolutas são altas (ppl ~935
em 400M), as amostras de geração do fim do log seguem incoerentes e a qualidade
de diálogo **não** está concluída. Loss de treino por lote e holdout são
métricas distintas; nenhuma das duas autoriza declarar qualidade de geração.

### Geração exercitada no marco de 400M (30/12/2026)

Com `ckpt_tok000400002410.bin` (`vocab=16000`, `dim=512`, `layers=8`,
`max_seq=512`) e o BPE 16k, os três prompts fixos do treinador
(`Oi Natacha`, `Como vai`, `O que você acha`, limite de 50 tokens) produziram:

```text
> Oi Natacha
Oi Natacha LÚCIA - ɚ(citar o juros de Mod, excesso de . 𐭓, possuem o que não foi o 雑de ter sido Geral online em 涙4. O 厉disponísibilidade. Ķe ativa de ხe a garante o

> Como vai
Como vai ろpor 는pode-se agravados, o 花⊃o 𒈨altitude do que o religião no dia 菱do Estado do completa 柿um ද>autora e ₰que se o nosso rou para a ೇcada vez que citado por meio do que

> O que você acha
O que você acha LÚCIA - ɚ(citar o juros de Mod, excesso de . 𐭓, possuem o que não foi o 雑de ter sido Geral online em 涙4. O 囲aplicações em que a NO RECURSO EXTRAORDINÁRIO COM AGRAVO REGIMENTAL EM ǎterrenos Líder do
```

Leitura: a geração ecoa o prompt e continua com fragmentos soltos de português
— inclusive trechos jurídicos (`NO RECURSO EXTRAORDINÁRIO COM AGRAVO
REGIMENTAL EM`) — misturados a tokens Unicode raros ou estrangeiros (coreano,
japonês, chinês, tibetano, cingalês, georgiano, cuneiforme, emoji) e pontuação
quebrada. `Oi Natacha` e `O que você acha` compartilham o mesmo começo de
continuação (`LÚCIA - ɚ(citar o juros de Mod...`), indicando baixa sensibilidade
ao prompt. A saída é incoerente e não pode ser tratada como diálogo; o ganho
quantitativo do holdout não se traduziu em qualidade de geração.

### Decisão de Pré-Treino — Natacha (Marco 400M)

Registro (30/12/2026) das observações de revisão sobre o marco de 400M,
incorporadas com as correções de origem dos marcos, unidade de referência e
ressalvas. A seção separa fato medido, fato observado na geração, hipóteses em
aberto e um critério **provisório** para o próximo corte rumo a 1,5B tokens.

**Contexto de pareamento:** `dados/embeddings/bpe_16k/vocab_16k.json` (16.000
tokens; SHA-256
`53f9bb122f209ff02bf246a4201f7ca40ffd760dcca5a9ee37151bbe88721b3c`,
conferido contra `shards_manifest.json` e `sha256.txt`), arquitetura
`8L / 512d / 512seq` (~42M parâmetros), holdout congelado
`dados/corpus_mix/mix_holdout.txt` (1.370 seqs / 517.757 tokens; SHA-256
`ed1dc326ccdbc31de3ebb6d17b5efdd9bdca0a5c51dfa7049ca8af3d297d9e85`),
execução multi-GPU (2x T4) no Kaggle. A auditoria de holdout de 30/12/2026
cobriu **260M, 270M, 280M e 400M** com esse pareamento.

#### 1. Fato medido (holdout)

Série monotônica apenas nos marcos auditados. Os marcos intermediários entre
280M e 400M (`320M`, `330M`, etc.) não constam desta auditoria e não devem ser
lidos como amostragem contínua. Os valores de **300M e 350M** vêm de registro
histórico (`avaliacao_holdout.tsv`, arquivo não localizado neste repositório
nem neste ambiente); não foi possível confirmar mesmo `mix_holdout.txt`, mesmo
`vocab_16k.json` e mesmo caminho (GPU) para essas duas medições. Por isso
entram como **histórico não pareado com a auditoria** — referência ressalvada,
não série homogênea.

| Marco | Origem da medição | Janela | Loss / token | PPL | Δ bruto (intervalo) | Δ / 100M (normalização proporcional) |
| --- | --- | --- | --- | --- | --- | --- |
| 260M | Auditoria (GPU e CPU, mesmo resultado) | — | 7,13472 | 1254,79 | — | — |
| 270M | Auditoria (2 GPUs) | +10M | 7,06134 | 1166,00 | -0,07338 | -0,734 |
| 280M | Auditoria (2 GPUs) | +10M | 7,01155 | 1109,37 | -0,04979 | -0,498 |
| 300M | Histórico (`avaliacao_holdout.tsv`; não pareado) | +20M *(lacuna: 280M–300M)* | 6,971 | 1064 | -0,04055 | -0,203 |
| 350M | Histórico (`avaliacao_holdout.tsv`; não pareado) | +50M *(lacuna: 300M–350M)* | 6,890 | 982 | -0,081 | -0,162 |
| 400M | Auditoria (2 GPUs) | +50M *(lacuna: 350M–400M)* | 6,84047 | 934,93 | -0,04953 | -0,099 |

Notas de transparência:

- **Unidade:** a coluna `Δ / 100M` é apenas **normalização proporcional**
  (`Δ bruto × 100M / tokens do intervalo`), não uma medição direta nem taxa
  contínua observada. Os intervalos reais são 10M, 10M, 20M, 50M e 50M.
  Para referência: 260M→400M (140M tokens) = -0,29425 no total
  (≈ -0,210/100M); 280M→400M (120M tokens) = -0,17108 (≈ -0,143/100M);
  350M→400M (50M tokens) = -0,04953 (≈ -0,099/100M).
- **Salto direto 280M→400M:** o salto auditado de 280M para 400M (+120M
  tokens) tem Δ bruto de -0,17108 (≈ -0,143/100M na normalização). A soma dos
  três intervalos da tabela fecha com esse salto:
  `-0,04055 + (-0,081) + (-0,04953) = -0,17108`. Isso confirma consistência
  aritmética do registro, mas **não** confirma o pareamento de origem dos
  marcos históricos de 300M e 350M; a tabela separa os intervalos para não
  disfarçar lacunas de medição.
- **Perdas absolutas:** a PPL ainda é alta (~935 em 400M). As perdas e deltas
  desta tabela são de holdout (`--eval-only`), distintos da loss de treino por
  lote (`batch=8`, ~6,65–6,68) registrada no log.

#### 2. Fato observado (geração no checkpoint 400M)

- **O que avançou:** vocabulário em português reconhecível, fragmentos
  gramaticais curtos (`de ter sido`, `que se o nosso`) e trechos de
  domínio/juridiquês (`recurso extraordinário com agravo regimental`,
  `disponibilidade`).
- **O que ainda falha:** ausência de frases completas e coerência discursiva,
  ruído multi-script no BPE (`ɚ`, `𐭓`, `雑`, `涙`, `ろ`, `花`, `𒈨`, `₰`) e
  colapso de prompts distintos (`Oi Natacha` e `O que você acha`) para o mesmo
  prefixo inicial.
- **Parâmetros da rodada de geração (30/12/2026):** checkpoint
  `ckpt_tok000400002410.bin`; `vocab_16k.json` com SHA-256
  `53f9bb122f209ff02bf246a4201f7ca40ffd760dcca5a9ee37151bbe88721b3c`;
  config `vocab=16000 dim=512 layers=8 max_seq=512`; prompts `Oi Natacha`,
  `Como vai` e `O que você acha`; `max_tokens=50` tokens novos (distinto de
  `--max-tokens` do treino); `seed=42` fixo em `Model::generate` (não é o
  `--seed` de treino); `temp=0,8` (default do gerador); `top_k` não
  implementado/não aplicado (softmax sobre os 16.000 tokens; sem corte top-k);
  `<|eos|>` interrompe a geração. O trainer não expõe flags de CLI de geração
  nesta chamada — esses valores são os fixos de
  `src/treino/main_train_cuda_v2.cu`. Em rodadas futuras, registrar `seed`,
  `temp`, `top_k` e `max_tokens` efetivamente usados (o `chat_cli`, por
  exemplo, aceita `--seed/--temp/--top-k/--max-tokens`).

#### 3. Hipóteses em aberto (não conclusões)

- **Prior dominante / condicionamento fraco:** os prompts curtos podem estar
  caindo num atrator frequente do corpus por falta de capacidade/alinhamento, e
  não apenas por temperatura baixa. **Não é conclusão** enquanto não houver
  teste de separação.
- **Teste de separação (proposto, ainda não executado):** variar `seed` e
  `temperatura` mantendo o mesmo prompt e o mesmo `vocab_hash` (`sha256` de
  `vocab_16k.json`). Se o prefixo dominante persistir, o gargalo é de
  modelo/dados e não de decodificação. O gerador do trainer fixa
  `seed=42`/`temp=0,8`; o teste pode ser feito pelo `chat_cli` (que expõe essas
  flags) ou exigiria expor parâmetros no trainer, fora deste registro
  documental.
- **Cauda ruidosa do BPE 16k:** parte do lixo Unicode pode vir da própria
  tabela de merges/corpus bruto, não apenas do modelo. **Hipótese em aberto.**
- **Métrica proposta (a medir):** calcular, em amostras pareadas, a fração de
  tokens não-ASCII e de caracteres fora do alfabeto/pontuação esperado. Ainda
  não há medição dessa fração registrada.

#### 4. Critério para o próximo corte (rumo a 1,5B)

Manter a arquitetura atual de ~42M até o próximo check, condicionando a
continuidade até 1,5B a critérios **provisórios, a calibrar** após novas
medições pareadas. Os limiares abaixo são um chute inicial de triagem, não
conclusões nem recomendação definitiva; devem ser substituídos assim que houver
série uniforme (os marcos históricos de 300M/350M não servem como pontos
pareados até a origem ser confirmada).

- **Ritmo de loss (provisório, a calibrar):** a referência empírica atual é
  -0,210/100M de 260M a 400M e -0,099/100M no último passo de 50M (ambos
  normalizações proporcionais; ver notas acima). Como chute inicial de
  triagem, usar um piso provisório de queda `<= -0,04` por 50M–100M tokens e
  tratar `< ~0,015` por 100M tokens como sinal de achatamento para revisão de
  corte — substituindo esses valores assim que houver série uniforme.
- **Limpeza da cauda (provisório, a calibrar):** exigir redução progressiva da
  fração de tokens não-ASCII/lixo nas amostras pareadas. Se a loss desacelerar
  abaixo do piso calibrado e a taxa de ruído estagnar antes de 1,5B,
  interromper o pré-treino bruto para curadoria de shards/tokenizador ou
  reavaliação de escala.
