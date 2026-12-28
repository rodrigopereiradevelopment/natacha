# Treino 1B no Kaggle (CUDA) — corpus, chunks, checkpoints e retomada

> **Documento histórico (Dezembro/2026):** descreve o fluxo antigo com
> `main_train_cuda`, BPE v2 e `gigaverbo_1b_limpo_final.txt` (chunks via
> `--init-pesos`/`--max-load-tokens`). O fluxo atual da Fase 7 é o trainer v2
> com BPE 16k, shards uint16, `--gpus 1|2`, retomada por `estado.json` e
> marcos 270M–400M no Hugging Face — ver
> [`pretreino_16k_shards.md`](pretreino_16k_shards.md) e `docs/STATUS.md`.

Este documento cobre o fluxo de pré-treino do corpus limpo de ~1B de palavras
em uma sessão Kaggle com GPU Tesla T4. Ele assume o binário
`main_train_cuda` compilado com `nvcc` e o corpus
`dados/embeddings/limpo/gigaverbo_1b_limpo_final.txt` (6,0 GB).

## 1. Montar o arquivo de treino em streaming

O `montar_treino_final.py` não carrega o corpus inteiro na RAM: lê linha a
linha, corta em blocos de até `--max-palavras-por-bloco`, intercala o Lore numa
janela móvel e grava uma sequência por linha (`\n`).

```bash
python3 scripts/treino/montar_treino_final.py \
    --gigaverbo dados/embeddings/limpo/gigaverbo_1b_limpo_final.txt \
    --lore-dir dados/embeddings/aprovado/fase6 \
    --saida dados/embeddings/treino_final_1b.txt \
    --max-gigaverbo-tokens 1006112576 \
    --max-palavras-por-bloco 128 \
    --lore-proporcao 0.01 \
    --janela-embaralhamento 10000
```

Notas:

- `--max-gigaverbo-tokens 0` significa "sem limite".
- `--lore-proporcao` é a fração alvo de blocos de Lore no total. Por padrão
  cada bloco de Lore é usado uma única vez; use `--lore-repetir` para reciclar.
- O C++ ignora linhas vazias, por isso gravamos uma sequência por linha em vez
  de `\n\n`.

## 2. Treinar em chunks (sem estourar a RAM)

O `load_data` agora aceita `--skip-tokens` e `--max-load-tokens`:

- `--max-load-tokens N`: carrega no máximo ~N tokens do corpus para a RAM.
- `--skip-tokens N`: pula as primeiras sequências até ~N tokens.
- `--init-pesos`: restaura `tokens_treinados`, `step`, `epoch`, `lr` e
  `dataset_offset` do `.json`. Se `--skip-tokens` não for passado, usa o
  `dataset_offset` salvo automaticamente.
- `--max-tokens N`: tokens a treinar **nesta execução** (relativo ao início da
  sessão), não um teto absoluto. Assim a mesma flag serve para continuar.

Exemplo de uma sessão que treina um chunk de ~50M de tokens:

```bash
./main_train_cuda \
    --treino dados/embeddings/treino_final_1b.txt \
    --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
    --epochs 1 --batch 16 --lr 3e-4 \
    --max-load-tokens 50000000 \
    --max-tokens 50000000 \
    --save-pesos /kaggle/working/natacha_1b_ckpt.bin \
    --save-every 10000000 \
    --keep-checkpoints 3 \
    > /kaggle/working/treino.log 2>&1
```

Na sessão seguinte, aponte `--init-pesos` para o `*_latest.bin` (ou para o
`natacha_1b_ckpt.bin`) e o leitor retoma do `dataset_offset` salvo:

```bash
./main_train_cuda \
    --treino dados/embeddings/treino_final_1b.txt \
    --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
    --epochs 1 --batch 16 --lr 3e-4 \
    --init-pesos /kaggle/working/natacha_1b_ckpt_latest.bin \
    --max-load-tokens 50000000 \
    --max-tokens 50000000 \
    --save-pesos /kaggle/working/natacha_1b_ckpt.bin \
    --save-every 10000000 \
    --keep-checkpoints 3 \
    > /kaggle/working/treino.log 2>&1
```

> Observação: o `dataset_offset` avança pelos tokens treinados na execução. Como
> o loop embaralha as sequências a cada época, a retomada é uma aproximação da
> posição no corpus (não repete do zero), suficiente para pré-treino. Para
> eliminar a sobreposição, treine com `--epochs 1` por chunk.

## 3. Checkpoints gerados

Com `--save-every` ativo, cada marco grava:

- `natacha_1b_ckpt.bin` + `.json` — caminho principal (compatibilidade);
- `natacha_1b_ckpt_tok_<gtok>.bin` + `.json` — marco versionado;
- `natacha_1b_ckpt_latest.bin` + `.json` — cópia do marco mais recente;
- os `--keep-checkpoints K` marcos mais recentes são mantidos; os antigos são
  podados (`.bin` e `.json`).

O `.json` contém, além da arquitetura:

```json
{
  "vocab_size": 8000,
  "dim": 256,
  "layers": 4,
  "max_seq": 128,
  "tokens_treinados": 5000000,
  "step": 1234,
  "epoch": 1,
  "lr": 0.0003,
  "dataset_offset": 5000000
}
```

## 4. Backup persistente (fora de `/kaggle/working`)

`/kaggle/working` é volátil. Use o helper para copiar os checkpoints para um
destino persistente (Google Drive montado, saída de Kaggle Dataset, etc.):

```bash
python3 scripts/treino/backup_checkpoints.py \
    --origem /kaggle/working \
    --destino /content/drive/MyDrive/natacha/ckpts \
    --prefixo natacha_1b \
    --manter 3
```

Em modo vigia (uma célula em paralelo ao treino):

```python
!python3 scripts/treino/backup_checkpoints.py \
    --origem /kaggle/working \
    --destino /content/drive/MyDrive/natacha/ckpts \
    --prefixo natacha_1b --manter 3 --watch --intervalo 60
```

Alternativas sem Drive:

- **Save Version**: rode o treino, pare no fim da sessão e use *Save Version*
  para congelar `/kaggle/working` como saída do notebook.
- **Kaggle Dataset**: copie os checkpoints para uma pasta e atualize um Dataset
  com `kaggle datasets version -p <pasta> -m "ckpt <gtok>"`.

Nunca dependa de um único arquivo em `/kaggle/working`: o `latest` + marcos +
backup externo cobrem queda de sessão e rotação.

## 5. Teste obrigatório de retomada (antes do 1B)

Rode um teste curto com 2M tokens e dois checkpoints, encerre e retome:

```bash
# 1) primeira execução
./main_train_cuda \
    --treino dados/embeddings/treino_final_1b.txt \
    --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
    --epochs 1 --batch 16 --lr 3e-4 \
    --max-tokens 2000000 --save-every 1000000 \
    --save-pesos /kaggle/working/teste_ckpt.bin \
    --keep-checkpoints 2 \
    > /kaggle/working/teste1.log 2>&1

# 2) retomada (mesmas flags; --init-pesos aponta para o latest)
./main_train_cuda \
    --treino dados/embeddings/treino_final_1b.txt \
    --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
    --epochs 1 --batch 16 --lr 3e-4 \
    --init-pesos /kaggle/working/teste_ckpt_latest.bin \
    --max-tokens 2000000 --save-every 1000000 \
    --save-pesos /kaggle/working/teste_ckpt.bin \
    --keep-checkpoints 2 \
    > /kaggle/working/teste2.log 2>&1
```

Confira no `teste2.log`:

1. **Carregamento sem erro de tamanho/config**: aparece
   `Pesos carregados de: .../teste_ckpt_latest.bin`.
2. **Contador e posição retomados**:
   ```
   [resume] tokens_treinados=... step=... epoch=... lr=... dataset_offset=...
   [resume] --skip-tokens automatico do checkpoint: ...
   [carregando] retomando em ~... tokens (offset pedido ...)
   ```
   O `tok=` do primeiro print de treino deve continuar acima do valor salvo,
   não voltar a zero.
3. **Continuidade da loss**: a loss deve partir do patamar onde parou (ex.:
   ~8,7), e não resetar para ~9,0 como se os pesos fossem aleatórios.

Se os três itens passarem, o fluxo de chunk + retomada está validado para o 1B.

## 6. Limites práticos

- `/kaggle/working` tem ~19,5 GiB. Cada checkpoint 4L/256d/8000 é ~58 MB; com
  `--keep-checkpoints 3` e `latest` são ~4 cópias (~232 MB), folgado.
- Ajuste `--max-load-tokens` ao tempo de GPU da sessão. Um chunk de 50M tokens
  mantém o uso de RAM baixo e permite retomar a cada sessão.
- O log usa `std::endl` nas linhas de progresso e checkpoint, então
  `> treino.log 2>&1` grava em tempo real mesmo se a aba cair.
