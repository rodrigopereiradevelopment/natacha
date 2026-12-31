# Pré-treino 16k — pretokenização, shards e retomada

Este documento descreve o caminho rápido para pré-treinar o Transformer
`16k / 512d / 8L / ff=2048 / max_seq=512` (~41,9M parâmetros) sem tokenizar o
corpus a cada execução e sem carregá-lo inteiro na RAM.

## Por que shards

O caminho antigo (`--treino mix_treino.txt`) fazia duas coisas caras:

- tokenização BPE de 5,2 GB em 1 thread (~31 min, ~2,8 MB/s);
- `vector<vector<int>>` com ~4M de linhas (~7 GB de RAM).

Com os shards uint16 o treino abre em segundos, usa ~130 MB por shard e o
restante fica em disco.

## Formato dos shards

Gerados por `scripts/treino/pretokenizar.py` (little-endian):

```
shard_NNNNN.tok
  "NTSH"            4 B
  versão            u32 = 1
  n_tok             u64
  sha256(vocab)     32 B
  tokens            u16[n_tok]

shard_NNNNN.idx
  "NTSI"            4 B
  versão            u32 = 1
  n_lin             u64
  offsets           u32[n_lin + 1]   início de cada linha + sentinela
```

`shards_manifest.json` registra `fonte_sha256`, `vocab_sha256`, `bos/eos`,
`max_seq`, `total_tokens`, `total_linhas` e, por shard, tokens/linhas/bytes e
sha256 do `.tok` e do `.idx`.

Cada linha vira `[bos] + ids + [eos]`. Linhas com mais de `max_seq` tokens são
**fatiadas** em janelas de `max_seq - 2` ids, cada uma com bos/eos próprios —
nada é truncado.

Gerar (≈20 min para o mix de 1,5B):

```bash
python3 scripts/treino/pretokenizar.py \
    --entrada dados/corpus_mix/mix_treino.txt \
    --saida-dir dados/pretok_16k \
    --vocab dados/embeddings/bpe_16k/vocab_16k.json \
    --model dados/embeddings/bpe_16k/bpe_16k.model \
    --max-seq 512 --tokens-por-shard 67108864
```

Saída atual: 23 shards, 1.507.557.666 tokens, 4.139.239 linhas, 2,9 GB.

## Treino com shards

```bash
./main_train_cuda_v2 --pretok dados/pretok_16k \
    --vocab dados/embeddings/bpe_16k/vocab_16k.json \
    --dim 512 --layers 8 --ff 2048 --max-seq 512 --heads 1 \
    --epochs 1 --batch 8 --lr 3e-4 --seed 42 \
    --max-tokens 250000000 \
    --save-dir ckpts --save-every 10000000 --keep 3 \
    --save-pesos ckpts/final.bin
```

Flags novas:

| Flag | Efeito |
|------|--------|
| `--pretok DIR` | usa `DIR/shards_manifest.json` em vez de `--treino` |
| `--shards-dir DIR` | onde estão os `.tok/.idx` (default: o próprio `--pretok`) |
| `--save-dir DIR` | checkpoints versionados + `estado.json` + rotação |
| `--save-every N` | grava checkpoint a cada N tokens |
| `--keep K` | mantém os K últimos `ckpt_tok*.bin` (default 3) |
| `--retomar` | retoma do estado salvo |
| `--state ARQ` | caminho do estado (default: `DIR/estado.json`) |
| `--seed N` | semente do shuffle de shards/linhas |
| `--gpus N` | treino em 1 (default) ou 2 GPUs (data parallel; exige `--batch` divisível por N) |
| `--gates-only` | roda o gate numérico CPU e P2–P9 e sai sem treinar (só build CUDA) |
| `--lr-schedule {constante,cosseno}` | schedule do LR por tokens (default `constante`, preserva execuções existentes) |
| `--lr-pico LR` | pico do cosseno (default: valor de `--lr`) |
| `--lr-final LR` | LR final do cosseno (default: `0.1 × --lr-pico`) |
| `--warmup-tokens N` | warmup linear de 0 até o pico em `N` tokens (default `0`) |
| `--alvo-tokens N` | total de tokens que ancora o fim do cosseno (obrigatório com `cosseno`) |

### Schedule de LR

No modo `constante` (default), `--lr` é usado diretamente e as demais flags de
schedule são ignoradas, mantendo a trajetória idêntica à anterior. No modo
`cosseno`, o LR de cada passo é calculado com o `gtok` de **entrada** do lote:
sobe linearmente de 0 até `--lr-pico` durante `--warmup-tokens`; depois cai em
cosseno (`0,5·(1+cos(π·progresso))`) até `--lr-final` em `--alvo-tokens`; após
o alvo permanece em `--lr-final`. `--warmup-tokens` deve ser menor que
`--alvo-tokens`.

A retomada usa o `gtok` já gravado no `estado.json` (sem mudar o formato) e
recalcula o LR a partir dele, sem reiniciar no pico. O log mostra os parâmetros
no início (`[lr] ... gtok_inicial=... lr_inicial=...`) e o LR do lote nas
linhas de perda (`tok=... loss=... lr=... batch=...`).

Teste de equivalência no host (`--treino` em lote fixo de 8 sequências,
`64d/2L/ff128/seq16/batch8/lr 3e-4/seed 42`, 300 épocas):

- `--lr-schedule constante`: 300 linhas `Epoch` idênticas à referência
  (sem tempo), terminando em `Epoch 300 loss=8.319 tok=38400`.
- `--lr-schedule cosseno --lr-pico 3e-4 --lr-final 3e-5 --warmup-tokens 3000
  --alvo-tokens 6000`: log mostrou `lr=0.0001536` em `tok=1664`, subindo a
  `lr=0.000299616` em `tok=3200`, descendo a `lr=0.000131975` em `tok=4864` e
  fixando `lr=3e-05` em `tok=6400`; retomada em `gtok=4096` mostrou
  `lr_inicial=0.000220426` (cosseno no ponto certo, não o pico).

O trainer confere `sha256(vocab_16k.json)` contra o manifesto; se o vocabulário
mudou, aborta em vez de usar ids inconsistentes.

## Retomada

Cada checkpoint grava `estado.json`:

```json
{
  "versao": 1,
  "epoca": 1,
  "max_seq": 512,
  "gpus": 1,
  "seed": 42,
  "pos_global": 1621,
  "total_linhas": 4139239,
  "gtok": 600234,
  "step": 811,
  "vocab_sha256": "53f9bb12…",
  "manifest": "dados/pretok_16k/shards_manifest.json",
  "checkpoint": "ckpts/ckpt_tok000000600234.bin"
}
```

O campo `gpus` grava quantas GPUs foram usadas no treino (estados antigos sem o
campo são lidos como `1`). Ao retomar com um número diferente de GPUs, o log
mostra `gpus_estado=... gpus_atual=...` e um `AVISO`; o próximo estado gravado
passa a refletir o treino atual.

`--retomar` carrega esse checkpoint e posiciona o cursor em `pos_global` sem
decodificar token algum. O shuffle é reproduzível por `(seed, época)`:

- ordem dos shards: `mt19937(seed + época*7919)`;
- permutação de linhas dentro do shard: `mt19937(seed ^ época*104729 ^ shard*2654435761)`.

Para a retomada ser **bit-a-bit** igual ao treino ininterrupto, o lote é sempre
completo e `--max-tokens` só é checado entre lotes (o excesso é de no máximo
`batch` sequências). Verificado com sha256 dos pesos.

## Rotação de checkpoints

`--keep 3` mantém apenas os três `ckpt_tok*.bin` mais recentes (≈1 GB na config
512d/8L, 335 MB cada). Os marcos maiores devem ser preservados fora da máquina:

```bash
export HF_TOKEN=hf_...
python3 scripts/treino/subir_marcos_hf.py \
    --save-dir ckpts --repo-id usuario/natacha-16k \
    --marcos 270000000,280000000,290000000,300000000,325000000,350000000,375000000,400000000 \
    --private --loop 600
```

O script envia o primeiro checkpoint que cruzou cada marco (`.bin` + `.json` e,
quando corresponde, o `estado.json`) e registra em `ckpts/subidos_hf.json` para
não reenviar.

## Data parallel em 2 GPUs (`--gpus 2`)

O modo padrão continua 1 GPU e usa exatamente o caminho sequencial anterior,
sem all-reduce. Com `--gpus 2`:

- `--batch` é o tamanho **global/efetivo** do lote (semântica A, o batch não
  dobra). Para `--gpus 2`, exige-se `--batch` divisível por 2; cada GPU recebe
  metade das sequências (em lotes parciais de fim de época, a GPU 0 recebe a
  sequência extra);
- cada GPU escala o backward por `1/bs_global` e mantém seu modelo e seus
  gradientes replicados; o otimizador `sgd_step` é aplicado uma vez por lote
  global, depois do all-reduce;
- os gradientes de cada GPU vivem em um único pool contíguo (`d_grads_pool`),
  com os ponteiros dos tensores fatiados por offset; o all-reduce soma o pool
  inteiro sem pack/unpack e sem alterar os gates P2–P9;
- o all-reduce usa `cudaMemcpyPeerAsync` quando `cudaDeviceCanAccessPeer`
  permite nas duas direções; caso contrário, cai para staging em memória pinned
  no host. O caminho escolhido é impresso uma vez no início e o tempo de cada
  passo aparece em `[dp] step=... all-reduce=... ms (P2P|HOST)`, com resumo
  por época e no fim do treino;
- `estado.json` grava `gpus=2`; retomar um estado salvo com 2 GPUs usando 1 GPU
  funciona e fica visível no log/estado, sem prometer bit-a-bit (a ordem de
  soma dos gradientes parciais difere): contadores (`gtok`, `pos_global`,
  `step`) permanecem iguais e pesos/loss ficam dentro da tolerância float32.

O teste comparativo reproduzível (1 GPU vs 2 GPUs e retomada 2→1 GPU) está em
`scripts/treino/test_dp_1v2.sh`, que usa `scripts/treino/comparar_natc.py` para
conferir os pesos tensor a tensor dentro da tolerância float32.

### Ganho de velocidade medido (Dezembro/2026)

Configuração exata do experimento: `--gpus 2`, `--batch 8` global (4 sequências
por GPU), `--dim 512 --layers 8 --ff 2048 --max-seq 512 --heads 1 --lr 3e-4
--seed 42`, sem alteração dos gates P2–P9.

Tempos medidos (relógio, por bloco de 10M tokens):

| Bloco | Modo | Tempo |
|---|---|---|
| 240M → 250M | 1 GPU | ~36 min (2.128 s, linha `Epoch 1 ... 2128s`) |
| 250M → 260M | 1 GPU | ~36 min |
| 260M → 270M | 2 GPUs (`--gpus 2`) | menos de 20 min |
| 270M → 280M | 2 GPUs | 19 min |
| 260M → 400M (140M tokens) | 2 GPUs | 17.260 s (~4h47m40s; ~20,5 min/10M em média) |

Ganho de velocidade medido: **~1,8x**, batendo com o teste isolado
(1,75x–1,85x). O holdout de 260M/270M/280M/400M foi medido com `--eval-only`
(ver abaixo) e mostra melhora monotônica, sem conclusão de qualidade de geração.

Custo de partida: o primeiro bloco com 2 GPUs levou ~40–43 min adicionais,
incluindo compilação `nvcc`, gates P2–P9, download do checkpoint e
carregamento dos pesos. Esse custo entra no tempo de sessão, mas não se repete a
cada bloco.

**Sessão completa medida (não é mais projeção):** a retomada de 260M rodou até
400M em 17.260 s, cobrindo 140.001.082 tokens a ~8.111 tokens/s (~20,5 min por
10M), sem quedas ou reinícios no log; o all-reduce P2P teve média de 35,8 ms
(máximo 36,3 ms) em 47.863 passos. O checkpoint de 400M
(`ckpt_tok000400002410.bin`) e `final.bin` foram salvos, e a rotação local
manteve 380M, 390M e 400M. A cota do Kaggle é de 30h por semana. O log bruto da
sessão está em `log360_400.txt` (não versionado).

Qualidade (loss de treino e holdout medidos; geração ainda incoerente): o log
trouxe a loss de treino por lote (`batch=8`) — bloco 260M–270M com média ~6,601
(faixa 6,580–6,664), bloco 270M–280M com média ~6,656 (faixa 6,621–6,673;
último lote 6,673), bloco 280M–290M com média ~6,677; marcos: 270M 6,621, 280M
6,673, 300M 6,676, 350M 6,660, 400M 6,656. Não houve melhora sustentada no
loss de treino e as amostras de geração do fim do log continuam incoerentes.
Em 30/12/2026 o holdout congelado (`mix_holdout.txt`, 1.370 sequências, 517.757
tokens) foi medido com `--eval-only` em 2 GPUs Tesla T4:

| Checkpoint | Loss/token | Perplexidade | Loss/sequência |
|---|---|---|---|
| `ckpt_tok000260001328.bin` (260M) | 7,13472 | 1254,79 | 7,11442 |
| `ckpt_tok000270002149.bin` (270M) | 7,06134 | 1166 | 7,04187 |
| `ckpt_tok000280000570.bin` (280M) | 7,01155 | 1109,37 | 6,99173 |
| `ckpt_tok000400002410.bin` (400M) | 6,84047 | 934,927 | 6,82166 |

A melhora é monotônica de 260M a 400M (loss/token −0,29425, ~4,1%;
perplexidade −25,5%), mas as perdas absolutas ainda são altas (ppl ~935 em
400M) e a geração segue incoerente. A auditoria pareada cobre apenas
260M/270M/280M/400M; valores históricos de 300M/350M (`avaliacao_holdout.tsv`)
não têm pareamento de holdout/vocab/GPU confirmado e entram só como referência
ressalvada. O critério provisório para o próximo corte rumo a 1,5B — limiares a
calibrar, normalização `/100M` proporcional e métrica de ruído não-ASCII — está
em `docs/arquitetura/experimentos.md`. Com `ckpt_tok000400002410.bin` e BPE 16k,
os três prompts fixos (50 tokens) repetem o prompt e misturam fragmentos de
português (inclusive jurídico) com tokens Unicode raros/estrangeiros e
pontuação quebrada; `Oi Natacha` e `O que você acha` repetem o mesmo começo de
continuação. Amostras completas em
`docs/arquitetura/experimentos.md`. Não há conclusão de qualidade de diálogo.

## Kaggle

`scripts/treino/kaggle_piloto_250m.sh`:

1. compila com `nvcc` (`CUDA_ARCH=sm_75` para T4, `sm_60` para P100);
2. roda `--gates-only` (P2–P9, GPU vs Eigen) e aborta se divergir;
3. treina com `--save-every 10000000 --keep 3` em 1 GPU (`GPUS=1`, default)
   ou 2 GPUs (`GPUS=2`, data parallel);
4. sobe os marcos atingidos (`MARCOS_HF` default:
   `270000000,280000000,290000000,300000000,325000000,350000000,375000000,400000000`)
   se `HF_REPO` estiver definido, em loop durante o treino e em uma varredura
   final one-shot ao terminar.

```bash
PRETOK_DIR=/kaggle/input/natacha-pretok-16k \
GPUS=1 MAX_TOKENS=400000000 \
HF_REPO=usuario/natacha-16k HF_TOKEN=hf_... \
    bash scripts/treino/kaggle_piloto_250m.sh
```

Os shards (2,9 GB) vão como Kaggle Dataset. `OUT_DIR` fica em
`/kaggle/working/natacha_ckpts`; `STATE` (default `$OUT_DIR/estado.json`) é
passado explicitamente via `--state`. Se a sessão cair, rodar de novo retoma
pelo estado (`RETOMAR=1`, default), inclusive trocando `GPUS=1`/`GPUS=2` com o
checkpoint oficial de 260M (`ckpt_tok000260001328.bin` + `estado.json`). Para
seguir do marco de 260M até 400M, usar `MAX_TOKENS=400000000`.

Estado atual (Dezembro/2026): a sessão retomada do checkpoint oficial de 260M
foi executada até 400M em `GPUS=2` (17.260 s, ~4h47m40s), gerando o checkpoint
de 400M e `final.bin`, com os marcos de 270M–400M no Hugging Face. O holdout de
260M/270M/280M/400M foi medido com `--eval-only` em 2 GPUs (loss/token 7,13472
→ 7,06134 → 7,01155 → 6,84047; ppl 1254,79 → 1166 → 1109,37 → 934,927), com
melhora monotônica. A loss absoluta segue alta e a geração do checkpoint de
400M nos três prompts fixos (50 tokens) continua incoerente (fragmentos de
português + tokens Unicode raros/estrangeiros); a qualidade de geração não está
concluída. A loss de treino do bloco 270M–280M foi registrada (média ~6,656;
faixa 6,621–6,673).
