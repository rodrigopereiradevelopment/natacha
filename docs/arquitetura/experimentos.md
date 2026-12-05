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
