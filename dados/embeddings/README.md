# Dados de treino — regra dos três níveis

Esta pasta separa **código**, **dado** e **recordação pessoal** para que o
repositório continue pequeno e reproduzível.

## Estrutura

```
dados/embeddings/
├── original/     # Fonte da verdade. Textos autorais ficam VERSIONADOS.
├── limpo/        # Derivado: deduplicação e filtro. FORA do git.
├── acentuado/    # Derivado: acentuação via LanguageTool. FORA do git.
├── tecnico/      # Texto declarativo separado da persona. VERSIONADO.
└── relatorios/   # Auditoria pequena (.txt). VERSIONADA.
```

## O que vai no git

| Caminho | Vai no git? | Por quê |
|---|---|---|
| `original/cenas_cotidianas/` | ✅ sim | Textos autorais escritos à mão. Não são regeneráveis. |
| `original/corpus_*.txt` (pequenos) | ✅ sim | Curadoria manual (Félix, casa, LSTM, ponte). |
| `original/corpus_natacha_220k.txt` | ❌ não | Grande (~1,4 MB) e gerado por expansão. |
| `original/corpus_opencode.txt` | ❌ não | Importado de fonte externa. |
| `original/corpus_wikipedia_dominio.txt` | ❌ não | Importado da Wikipédia. |
| `limpo/` | ❌ não | Regerado por `scripts/normalizacao/limpar_corpus.py`. |
| `acentuado/` | ❌ não | Regerado por `scripts/normalizacao/colocar_acentos.py`. |
| `tecnico/` | ✅ sim | Separação curada (118 linhas) para uso em outra fase, fora do corpus de persona. |
| `relatorios/` | ✅ sim | Pequenos e úteis para a banca (auditoria do processo). |

## Pipeline

```
original/ ──limpar_corpus.py──▶ limpo/ ──colocar_acentos.py──▶ acentuado/
                  │                        │
                  └──── relatorios/ ◀──────┘
```

Rodando a partir da **raiz do projeto**:

```bash
python3 scripts/normalizacao/limpar_corpus.py
python3 scripts/normalizacao/colocar_acentos.py
```

## Corpus histórico da fase 3 (fixture)

`acentuado/corpus_natacha_acentuado.txt` é o corpus histórico da fase 3
(3.417 linhas / 164.373 palavras, hash `ef2c1c805f72f0bf22264878593daf0fdc0b386a47c5c5798c3235f82a17f53d`).
Cumpriu o papel de embeddings e de teste dos scripts de dedup, acento e
pontuação. Sua forma é predominantemente narração de lista: não deve ser
reescrito nem entrar no treino da fase 6. Fica congelado como artefato/fixture.

O treino da fase 6 usa apenas os 13 arquivos aprovados listados em
`docs/arquitetura/corpus_fase6.md`.

## Corpus técnico separado

`tecnico/corpus_tecnico.txt` contém 118 linhas declarativas (C++, redes,
sistemas) que estavam misturadas ao corpus de identidade. Elas não são voz da
persona e ficam fora do treino de persona; `tecnico/origem.tsv` guarda a linha
de origem e a região de cada uma para auditoria.

## Pesos e vetores

`word2vec_v39.json`, `lstm_pesos.json`, `output_pesos.json` e afins **não**
são versionados: são grandes e regeneráveis pelo treino. O `EmbeddingManager`
grava um cache binário (`word2vec_v39.json.bin`) ao lado do JSON na primeira
carga — esse cache acelera o fluxo legado de embeddings (de ~12 s para ~0,1 s
na inicialização), mas **não** é usado pelo chat da Fase 6.

O chat da Fase 6 (`chat_cli.cpp` / `natacha_chat`) lê diretamente o binário
**NATC v1** indicado por `--pesos` e o vocabulário **BPE v2**
(`dados/embeddings/holdout/fase6/bpe_v2/vocab.json`). Os `.bin` ficam fora do
Git, em `/home/rodrigo/natacha_artefatos/`.

## Recordação pessoal

Imagens da galeria (`pessoal/galeria/`) **não** entram no repositório. Elas
são memória afetiva do projeto, não código nem dado de treino. Mantenha um
backup externo (HD, nuvem pessoal) — o git não é esse backup.
