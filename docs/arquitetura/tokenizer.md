# Tokenizer — Natacha

## Objetivo

O Tokenizer é responsável pela normalização Unicode e pela transformação de textos em tokens.

Foi desenvolvido em C++17 com ICU, preservando informações linguísticas e técnicas importantes para o projeto Natacha.

## Modos de operação

### NATACHA

Modo padrão, voltado à preservação de informações.

Características:
- Converte letras para minúsculas por padrão.
- Preserva acentos por padrão.
- Reconhece letras e números Unicode.
- Preserva identificadores técnicos.
- Mantém conectores internos: hífen, apóstrofo e ponto.
- Reconhece sufixos técnicos `+` e `#`.
- Preserva identificadores com sublinhado.
- Tamanho mínimo padrão: 1.
- Tamanho máximo padrão: sem limite.

Exemplos:

| Entrada | Token |
|---|---|
| Word2Vec | word2vec |
| C++ | c++ |
| C# | c# |
| Next.js | next.js |
| bem-estar | bem-estar |
| d'água | d'água |
| minha_variavel | minha_variavel |

### GENSIM_COMPAT

Modo destinado à compatibilidade com o pré-processamento utilizado no treinamento original do Word2Vec v38.

Referência: Gensim 4.4.0, utilizando:

`simple_preprocess(texto, deacc=False, min_len=2)`

Características:
- Converte para minúsculas por padrão.
- Preserva acentos.
- Utiliza regras Unicode para identificação de palavras.
- Preserva sublinhados internos.
- Descarta tokens iniciados por sublinhado.
- Divide identificadores técnicos conforme as regras de tokenização.
- Tamanho mínimo padrão: 2.
- Tamanho máximo padrão: 15.

A implementação foi comparada com o Gensim 4.4.0 em casos representativos de Unicode e identificadores.

Essa validação não representa equivalência formal para todos os caracteres Unicode.

## Configuração

A configuração é realizada por `ConfigTokenizer`.

Parâmetros:

| Parâmetro | Padrão | Descrição |
|---|---|---|
| modo | NATACHA | Modo de tokenização |
| converter_minusculas | true | Converte o texto para minúsculas |
| remover_acentos | false | Remove marcas diacríticas após decomposição Unicode |
| tamanho_minimo | automático | Limite mínimo do token |
| tamanho_maximo | automático | Limite máximo do token |

Os limites podem ser personalizados.

Quando `tamanho_minimo` ou `tamanho_maximo` não são informados, são utilizados os padrões do modo escolhido.

Uma configuração com tamanho mínimo maior que o máximo gera `std::invalid_argument`.

## API

Arquivo de cabeçalho:

`include/natacha/tokenizer.hpp`

Implementação:

`src/embeddings/tokenizer.cpp`

Namespace:

`natacha`

Operações disponíveis:

- `normalizar(texto)`: normaliza o texto e retorna uma string UTF-8.
- `tokenizar(texto)`: transforma um texto em uma lista de tokens.
- `tokenizarLote(textos)`: processa vários textos e retorna uma lista de listas de tokens.

## Unicode e ICU

A implementação utiliza ICU para:

- Conversão entre UTF-8 e UnicodeString.
- Classificação de caracteres Unicode.
- Conversão para minúsculas.
- Decomposição Unicode NFD.
- Remoção opcional de marcas diacríticas.

A remoção de acentos é opcional e não deve ser confundida com o comportamento padrão do treinamento v38.

## BPE v2 (Fase 6 / Transformer)

O pipeline do Transformer usa um tokenizador **BPE v2**, separado do
`Tokenizer` ICU descrito acima. A implementação de referência está em
`src/embeddings/main_train_eigen.cpp` (`BPETokenizer`) e é espelhada no
`chat_cli.cpp`.

### Artefatos

| Arquivo | Conteúdo |
|---|---|
| `dados/embeddings/holdout/fase6/bpe_v2/vocab.json` | 8000 tokens no formato `{token: id}` |
| `dados/embeddings/holdout/fase6/bpe_v2/bpe_natacha_v2.model` | modelo SentencePiece de origem |
| `dados/embeddings/holdout/fase6/bpe_v2/bpe_natacha_v2.vocab` | vocabulário textual |
| `dados/embeddings/holdout/fase6/bpe_v2/merges.txt` | lista de peças (não pares de merge) |
| `dados/embeddings/holdout/fase6/bpe_v2/vocab.meta.json` | metadados de treino (corpus, hash, data) |

### Tokens especiais

- `<unk> = 0`
- `<s> = 1`
- `</s> = 2`
- `<pad> = 3`

O chat exige que os quatro existam e que os IDs sejam distintos.

### Marcador de espaço

O BPE v2 usa `▁` (U+2581) como **sufixo** de fim de palavra
(`treat_whitespace_as_suffix`): `"o"` vira `o▁`, `"de"` vira `de▁`. O marcador
entra como símbolo normal e participa dos merges.

### Codificação

1. O texto é dividido em palavras por espaços/tabs/quebras de linha.
2. Cada palavra recebe o sufixo `▁`.
3. A palavra é quebrada em caracteres UTF-8.
4. Em cada passo, o par adjacente cuja concatenação existe no `vocab.json` e
   tem o **menor ID** é fundido.
5. O resultado é mapeado para IDs; peças ausentes caem em `<unk>`.

A ordem de merges é **inferida dos IDs** do `vocab.json` (menor ID = merge mais
antigo/maior score), não lida de `merges.txt`. Essa premissa foi validada
contra o SentencePiece para o vocabulário atual; se o vocabulário for
regenerado, revalidar antes do treino.

O encode não aplica `nmt_nfkc`: `²` vira `<unk>` (o SentencePiece normalizaria
para `2`), e maiúsculas acentuadas ausentes do `.vocab` também caem em `<unk>`.
O encode também não converte para minúsculas nem remove acentos; a normalização
é responsabilidade do corpus.

### Decodificação

- Remove `<s>`, `</s>`, `<pad>` e `<unk>`.
- Troca `▁` por espaço.
- Colapsa espaços repetidos e remove espaço final.

### Validação

- `test_tokenizer`: 33 testes OK.
- `test_tokenizer_prod`: 22 testes OK.
- O encode C++ reproduziu o SentencePiece no holdout (314/315 linhas com IDs
  idênticos; 3916/3917 palavras).

## BPE 16k (pré-treino da Fase 7)

O pré-treino 16k usa um vocabulário BPE próprio, separado do BPE v2 da Fase 6.
A implementação de referência está em `src/embeddings/main_train_eigen.cpp`
(`BPETokenizer`) e é espelhada no `chat_cli.cpp`; o trainer CUDA v2 consome os
ids já pretokenizados nos shards.

### Artefatos

| Arquivo | Conteúdo |
|---|---|
| `dados/embeddings/bpe_16k/vocab_16k.json` | 16.000 tokens no formato `{token: id}` |
| `dados/embeddings/bpe_16k/bpe_16k.model` | modelo SentencePiece de origem |
| `dados/embeddings/bpe_16k/vocab.json` | aliases do vocabulário no mesmo formato |
| `dados/embeddings/bpe_16k/bpe_16k.vocab` | vocabulário textual |
| `dados/embeddings/bpe_16k/merges.txt` | lista de peças |
| `dados/embeddings/bpe_16k/vocab.meta.json` | metadados de treino (corpus, hash, data) |
| `dados/embeddings/bpe_16k/sha256.txt` | hashes dos artefatos |

A amostra de treino `amostra_tokenizer_16k.txt` (399,8 MB; Carolina 55% +
Madras1 real 45%) fica fora do Git. `vocab_16k.json` e os demais artefatos do
diretório são versionados.

### Tokens especiais

- `<|unk|> = 0`
- `<|bos|> = 1`
- `<|eos|> = 2`
- `<|pad|> = 3`
- `<|user|> = 4`
- `<|assistant|> = 5`

O `chat_cli` aceita tanto essa convenção quanto a do BPE v2
(`<unk>/<s>/</s>/<pad>`). O `--vocab` padrão do chat continua sendo o BPE v2;
para usar um checkpoint 16k, aponte `--vocab` para
`dados/embeddings/bpe_16k/vocab_16k.json`.

### Uso no pré-treino e integridade

- Os shards uint16 de `dados/pretok_16k` são gerados por
  `scripts/treino/pretokenizar.py` com `--vocab vocab_16k.json --model
  bpe_16k.model`; `shards_manifest.json` grava `vocab_sha256`.
- O trainer v2 valida `sha256(vocab_16k.json)` contra o manifesto e aborta se o
  vocabulário mudou.
- `max_id=15999` é o emoji 🥉 (não é `<|pad|>`); nenhum id especial vaza para o
  treino.
- O marcador `▁` é sufixo de fim de palavra (`o▁`, `de▁`), como no BPE v2.

### Normalização NFKC e paridade

- `src/embeddings/nfkc.hpp` reproduz o `nmt_nfkc` do SentencePiece:
  `nfkc_tabela.hpp` é gerado por `scripts/dados/gerar_nfkc_header.py`,
  complementado por `nfkc_overrides.json` (46 exceções) e
  `nfkc_comp_excl.json` (261 composições não aplicadas).
- Paridade medida em `scripts/treino/validar_bpe_cpp.py`: **99,998%**
  (631.048/631.059 linhas idênticas), com 11 divergências restantes em texto
  hebraico/árabe.

## Integração com Word2Vec v38

O treinamento original foi realizado em Python com Gensim 4.4.0.

O pipeline original utiliza:

- Leitura das fontes linha por linha.
- Ignorar linhas vazias.
- Ignorar linhas iniciadas por `#`.
- Tokenização individual de cada linha.
- Descartar frases com menos de três tokens.
- Repetições configuradas por fonte.
- Parâmetros de treinamento preservados no script original.

O Tokenizer implementa somente a normalização e a tokenização.

A leitura dos arquivos, repetição das fontes, filtragem de frases e montagem do corpus são responsabilidades de um futuro componente CorpusLoader.

O objetivo é migrar o pipeline para C++ sem confundir tokenização com preparação do corpus.

## Dependências

- C++17
- GCC ou compilador C++17 compatível
- ICU `icu-uc`
- CMake 3.15 ou superior

## Compilação e testes

Configuração:

`cmake -S . -B build-tokenizer`

Compilação:

`cmake --build build-tokenizer --target test_tokenizer -j2`

Execução dos testes:

`ctest --test-dir build-tokenizer --output-on-failure`

## Cobertura atual

A suíte de testes contempla:

1. Normalização e conversão para minúsculas.
2. Preservação de acentos.
3. Remoção opcional de acentos.
4. Preservação de informações no modo NATACHA.
5. Identificadores técnicos e palavras compostas.
6. Casos representativos de compatibilidade com Gensim 4.4.0.
7. Texto vazio e pontuação.
8. Limites personalizados.
9. Configuração inválida.
10. Processamento em lote.

## Estado

Implementação inicial concluída.

Biblioteca independente configurada no CMake.

Testes automatizados registrados no CTest.

A integração com o pipeline completo de migração do Word2Vec v38 permanece como próxima etapa.
