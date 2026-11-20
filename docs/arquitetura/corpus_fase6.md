# Corpus da fase 6 — manifesto

**Data:** 2026-11-19
**Estado:** revisão final; primeiro commit da fase 6. Nenhum corpus foi aplicado ou movido.
**Decisão:** o corpus histórico da fase 3 fica congelado como artefato/fixture e não entra no treino da fase 6. A fase 6 começa com os 13 arquivos aprovados abaixo.

## 1. Escopo

Esta seleção usa apenas textos autorais já existentes em `dados/embeddings/original/`.
Não há reescrita de cena nesta etapa. A única transformação feita foi a remoção dos
cabeçalhos `CENA N` de dois arquivos que vieram de lote:

- `trabalho _e_projetos.txt` (50 cabeçalhos removidos);
- `cenas_casa_rotina.txt` (47 cabeçalhos removidos).

O `trabalho _e_projetos.txt` foi aprovado usando a cópia limpa. O
`cenas_casa_rotina.txt`, o `recusas_eticas.txt` e o `visitas_externas` ficaram em
`revisar`.

## 2. Método reproduzível

### 2.1 Linhas, palavras e diálogo

Contagem feita a partir da raiz do projeto:

```bash
# linhas não vazias e palavras
for f in CAMINHO; do
  printf '%s\t' "$f"
  grep -c . "$f" | tr -d '\n'
  printf '\t'
  wc -w < "$f"
done

# diálogo estrito: linha começa com travessão ou aspas
grep -cE '^[[:space:]]*[—–"-]' "$f"

# variante com dois-pontos (diagnóstico; inclui falsos positivos de prosa)
grep -cE '^[[:space:]]*([—–"-]|[^:]{1,30}: )' "$f"
```

Definições usadas:

- **linha:** linha não vazia (`grep -c .`);
- **palavra:** token separado por espaço (`wc -w`, equivalente a `\S+`);
- **diálogo estrito:** linha que começa com `—`, `–`, `-` ou `"`, depois de espaços;
- **diálogo com dois-pontos:** a definição estrita mais `^[^:]{1,30}: `.
  Esse número é apenas diagnóstico e não entra no total, porque em prosa ele
  captura construções como `A casa inteira parecia prender a respiração: ...`.

### 2.2 Checagem de molde

Contagem com Python sobre o texto integral:

```python
import re

t = open(caminho, encoding="utf-8").read()

ignora = len(re.findall(r"\bignora\b", t, re.I))
nao_vou = len(re.findall(r"não\s+vou\b", t, re.I))
pergunta_nao = len(re.findall(r"\?\s*não\b", t, re.I))
molde = len(re.findall(r"não\s+vou\b[^.!?;\n]{1,120},\s*vou\b", t, re.I))
```

A abertura mais frequente foi contada sobre as falas estritas: primeira palavra
da fala, sem travessão/aspas, em minúsculas. Para `visitas_externas`, que não tem
falas em linha própria, foi usada a abertura das linhas do arquivo.

Critérios de bloqueio:

| Critério | Limite | Efeito |
|---|---:|---|
| `não vou X, vou Y` | > 0 | `revisar` |
| `ignora` como reação da Natacha | > 0 | `revisar` |
| `? não` como padrão real de recusa | > 0 | `revisar` |
| abertura de fala dominante | > 20% em arquivo com 10+ falas | `revisar` |
| linhas começando com `Uma` (template de lista) | > 50% | `revisar` |
| cabeçalho `CENA N` restante | > 0 | `revisar` |

Ocorrências isoladas de `ignora` ou `? não` que não são reação da Natacha foram
conferidas no texto e registradas como falso positivo, não como molde.

### 2.3 Hash

```bash
sha256sum CAMINHO
```

Todos os hashes abaixo foram calculados em **2026-11-19**, sobre os bytes atuais
dos arquivos.

### 2.4 Classificação de modo

O modo é uma classificação de leitura, não um julgamento de qualidade:

- **diálogo:** 50% ou mais das linhas não vazias são diálogo estrito;
- **misto:** entre 1% e 49% das linhas são diálogo estrito;
- **narrativa:** 0% de diálogo estrito, mesmo quando há fala entre aspas no meio
  da prosa ou discurso indireto.

Essa coluna existe para não somar cenas de diálogo e cenas narrativas como se
fossem a mesma coisa. A proporção de diálogo por linha não é a proporção por
palavra; veja a seção 3.1.

## 3. Arquivos aprovados

| Arquivo | Modo | Caminho real usado | Linhas | Palavras | Diálogo estrito | % linhas | Abertura top (falas) | Status |
|---|---|---|---|---:|---:|---:|---:|---|---|
| `casa_e_rotina` | diálogo | `dados/embeddings/original/cenas_cotidianas/casa_e_rotina.txt` | 170 | 2.203 | 116 | 68,2% | `você` 11/116 (9,5%) | aprovado |
| `emocional_e_ciencia` | diálogo | `dados/embeddings/original/cenas_cotidianas/emocional_e_ciencia.txt` | 312 | 4.380 | 222 | 71,2% | `você` 27/222 (12,2%) | aprovado |
| `eventos_e_aprendizado` | diálogo | `dados/embeddings/original/cenas_cotidianas/eventos_e_aprendizado.txt` | 163 | 2.239 | 109 | 66,9% | `então` 8/109 (7,3%) | aprovado |
| `festa_junina` | diálogo | `dados/embeddings/original/cenas_cotidianas/festa_junina.txt` | 65 | 942 | 43 | 66,2% | `ele` 6/43 (14,0%) | aprovado |
| `natal` | diálogo | `dados/embeddings/original/cenas_cotidianas/natal.txt` | 55 | 898 | 36 | 65,5% | `ele` 6/36 (16,7%) | aprovado |
| `noite_da_leitura` | diálogo | `dados/embeddings/original/cenas_cotidianas/noite_da_leitura.txt` | 113 | 1.692 | 75 | 66,4% | `você` 8/75 (10,7%) | aprovado |
| `noite_de_musica` | diálogo | `dados/embeddings/original/cenas_cotidianas/noite_de_musica.txt` | 139 | 1.966 | 93 | 66,9% | `então` 9/93 (9,7%) | aprovado |
| `trabalho_e_projetos` | diálogo | `dados/embeddings/limpo/fase6/trabalho_e_projetos.txt` | 325 | 3.931 | 206 | 63,4% | `o` 11/206 (5,3%) | aprovado |
| `aniversario_primeiro_neoronio` | narrativa | `dados/embeddings/original/cenas_cotidianas/aniversario_primeiro_neoronio.txt` | 25 | 1.704 | 0 | 0,0% | fala entre aspas na prosa¹ | aprovado |
| `almoco_domingo` | narrativa | `dados/embeddings/original/cenas_cotidianas/almoco_domingo.txt` | 50 | 5.442 | 0 | 0,0% | discurso indireto² | aprovado |
| `churrasco_familia` | narrativa | `dados/embeddings/original/cenas_cotidianas/churrasco_familia.txt` | 50 | 5.062 | 0 | 0,0% | discurso indireto² | aprovado |
| `secao_pipoca` | narrativa | `dados/embeddings/original/cenas_cotidianas/secao_pipoca.txt` | 50 | 5.490 | 0 | 0,0% | discurso indireto² | aprovado |
| `corpus_original` | misto | `dados/embeddings/original/corpus_original.txt` | 51 | 3.740 | 5 | 9,8% | `isso` 1/5 (20%, amostra pequena) | aprovado |
| **Total** | — | **13 arquivos** | **1.568** | **39.689** | **905** | **57,7%** | — | — |

¹ `aniversario_primeiro_neoronio` tem 5 linhas com falas entre aspas no meio da
prosa; por isso a contagem estrita dá 0.

² `almoco_domingo`, `churrasco_familia` e `secao_pipoca` usam discurso indireto
ou fala embutida, não linha de diálogo. A contagem estrita não mede a qualidade
da cena nesses casos.

O `trabalho_e_projetos` é o único derivado da tabela. A fonte é
`dados/embeddings/original/cenas_cotidianas/trabalho _e_projetos.txt`
(375 linhas, 4.303 palavras, 50 cabeçalhos `CENA`). A cópia usada tem 325 linhas
e 3.931 palavras, sem cabeçalhos. A receita de reprodução está na seção 4.1.

### 3.1 Mix de diálogo e narrativa

| Modo | Arquivos | Linhas | Palavras | Diálogo estrito | % diálogo no grupo | % das palavras do corpus |
|---|---:|---:|---:|---:|---:|---:|
| diálogo | 8 | 1.342 | 18.251 | 900 | 67,1% | 46,0% |
| misto | 1 | 51 | 3.740 | 5 | 9,8% | 9,4% |
| narrativa | 4 | 175 | 17.698 | 0 | 0,0% | 44,6% |
| **Total** | **13** | **1.568** | **39.689** | **905** | **57,7%** | **100,0%** |

A proporção de **57,7%** é de **linhas**, não de palavras. Em palavras, os quatro
arquivos narrativos somam **17.698 palavras (44,6%)** do corpus aprovado, contra
**18.251 palavras (46,0%)** dos oito arquivos de diálogo. O mix real é, portanto,
quase meio a meio; somar tudo como “diálogo” esconderia isso.

Os seis candidatos com 0% de diálogo estrito são: `aniversario_primeiro_neoronio`,
`almoco_domingo`, `churrasco_familia`, `secao_pipoca`, `recusas_eticas` e
`visitas_externas`. Desses, quatro ficam aprovados como **narrativa** e dois
ficam em **revisar**.

### 3.2 Checagem de abertura no conjunto final

Além da checagem por arquivo, a abertura foi medida no conjunto dos 13 aprovados:
1.568 linhas não vazias e 905 falas estritas. A abertura é a primeira palavra,
sem marcador de fala, em minúsculas.

| Abertura | Linhas (de 1.568) | % linhas | Falas (de 905) | % falas |
|---|---:|---:|---:|---:|
| `o` | 126 | 8,0% | 24 | 2,7% |
| `você` | 81 | 5,2% | 77 | 8,5% |
| `ele` | 79 | 5,0% | 51 | 5,6% |
| `a` | 69 | 4,4% | 21 | 2,3% |
| `não` | 65 | 4,1% | 60 | 6,6% |
| `então` | 60 | 3,8% | 60 | 6,6% |
| `Natacha` | 57 | 3,6% | 0 | 0,0% |
| `Um` | 13 | 0,8% | 2 | 0,2% |
| `Uma` | 4 | 0,3% | 1 | 0,1% |

Nenhuma abertura passou de 10%. A maior abertura de linha é `o` (8,0%) e a maior
abertura de fala é `você` (8,5%). O item 4 da revisão está fechado para o conjunto
atual; a checagem será repetida depois da limpeza de acentuação, porque
maiúsculas e acentos podem mudar a primeira palavra.

### 3.3 Política de mistura para o treino

Alvo: **50% das palavras de diálogo e 50% de narrativa** por época. Para este
alvo, `corpus_original` (misto) entra no pool narrativo, porque é prosa com
poucas falas em linha própria.

A mistura bruta atual é:

- diálogo: 18.251 palavras (46,0%);
- narrativa + misto: 21.438 palavras (54,0%).

O sampler deve **reamostrar**, não descartar arquivos: cada época retira
aproximadamente metade das palavras do pool de diálogo e metade do pool
narrativo, proporcionalmente ao tamanho de cada arquivo. A seed e as proporções
efetivas devem ser registradas no script de treino.

## 4. Hashes dos arquivos incluídos

Data de referência: **2026-11-19**.

| Arquivo | sha256 |
|---|---|
| `casa_e_rotina` | `22280472f64c6d773fe7409e0265b5ce3c12f2d97baa48b357563c315e6f0323` |
| `emocional_e_ciencia` | `e0d86b6f033660d2b89aa10797596893088868e006fa83165634e50be500678e` |
| `eventos_e_aprendizado` | `41e5a68a9a06b53df9f2ccb14260ba96d21e34f736b57e1ad60f0961ae9df265` |
| `festa_junina` | `bc0acb91ae81215ff28d19c3dd27a65b58c49aa13aba6633c1a4fe6293c79e40` |
| `natal` | `eb12b3027a4a6a3e6ce063b1c891746a3cd0e2d1b43ace905abdfb0c974f59cb` |
| `noite_da_leitura` | `5acb1b839f6691a48a84abec17f63f5032f9bf9e42b4737198310084f35cff26` |
| `noite_de_musica` | `a2840d92c0a655afa0feb463d3cfaffdc3bf92e56b9794ba7c7daf485c819b4d` |
| `trabalho_e_projetos` (cópia usada) | `4e4a22e102c60b118b015f9a15c3b8fbb471ebb757c1626c5b3c17a75bd52f70` |
| `aniversario_primeiro_neoronio` | `ab9d0983980e94820a24836351ad0d4954d5b90be451b85c125b26468856b07a` |
| `almoco_domingo` | `c732d8379236c22d0d8ab61069532f6eca34c3645d6b1782ac9614cc8d6db391` |
| `churrasco_familia` | `047ef2d19ab39c00da2f9e527cacaa76a610cec7e416179ecf5357cd8f2561ba` |
| `secao_pipoca` | `2f31f4dac85283ba69cea255896771796b996b325223c7d42f7cb818d4b5ee26` |
| `corpus_original` | `7f3d3526052dd4624e55d7d749c5fa9107e3a4ce880e1f3fc029e694fd78475a` |

### 4.1 Reprodutibilidade do `trabalho_e_projetos`

O arquivo usado no treino é a cópia limpa, que fica em `limpo/fase6/` e **não
entra no git** (`.gitignore`). Para outra pessoa reproduzir exatamente o mesmo
arquivo, ficam registrados os três elementos:

| Elemento | Caminho ou comando | sha256 |
|---|---|---|
| Fonte (versionada) | `dados/embeddings/original/cenas_cotidianas/trabalho _e_projetos.txt` | `fa3e3665a5a7591723fc48018b389521b6782667a53e371668774744be699f23` |
| Script de limpeza | `scripts/normalizacao/limpar_cenas_fase6.py` | `ab96f08e00246feeddddbce9a4a0afe0e70df9f65e59e9bdd8399d6dfb2951fc` |
| Cópia usada | `dados/embeddings/limpo/fase6/trabalho_e_projetos.txt` | `4e4a22e102c60b118b015f9a15c3b8fbb471ebb757c1626c5b3c17a75bd52f70` |

Comando exato:

```bash
python3 scripts/normalizacao/limpar_cenas_fase6.py \
  'dados/embeddings/original/cenas_cotidianas/trabalho _e_projetos.txt' \
  dados/embeddings/limpo/fase6/trabalho_e_projetos.txt
```

O script remove apenas linhas que começam com `CENA`, `Cena` ou `cena` seguido de
número e falha se ainda restar algum cabeçalho. Rodado sobre a fonte acima, ele
produz um arquivo com hash idêntico ao da cópia usada. O mesmo script reproduz a
cópia limpa de `cenas_casa_rotina` (47 cabeçalhos removidos).

### 4.2 Hashes dos arquivos acentuados (`acentuado/fase6/`)

Saída da limpeza mínima (acentos e maiúsculas de nomes da lore), lendo de
`limpo/fase6/` e gravando em `acentuado/fase6/`. Os 11 arquivos não alterados
têm hash idêntico ao de `limpo/fase6/` (e à seção 4). O `trabalho_e_projetos`
sofreu a troca `felix` → `Félix` (35 ocorrências), portanto seu hash mudou.

| Arquivo | sha256 |
|---|---|
| `casa_e_rotina` | `22280472f64c6d773fe7409e0265b5ce3c12f2d97baa48b357563c315e6f0323` |
| `emocional_e_ciencia` | `e0d86b6f033660d2b89aa10797596893088868e006fa83165634e50be500678e` |
| `eventos_e_aprendizado` | `41e5a68a9a06b53df9f2ccb14260ba96d21e34f736b57e1ad60f0961ae9df265` |
| `festa_junina` | `bc0acb91ae81215ff28d19c3dd27a65b58c49aa13aba6633c1a4fe6293c79e40` |
| `natal` | `eb12b3027a4a6a3e6ce063b1c891746a3cd0e2d1b43ace905abdfb0c974f59cb` |
| `noite_da_leitura` | `5acb1b839f6691a48a84abec17f63f5032f9bf9e42b4737198310084f35cff26` |
| `noite_de_musica` | `a2840d92c0a655afa0feb463d3cfaffdc3bf92e56b9794ba7c7daf485c819b4d` |
| `trabalho_e_projetos` (acentuado) | `bda9d7b3f48927553c3a8f85040b82e0f63a03d4525f3a89a1950007ff33217f` |
| `aniversario_primeiro_neoronio` | `ab9d0983980e94820a24836351ad0d4954d5b90be451b85c125b26468856b07a` |
| `almoco_domingo` | `c732d8379236c22d0d8ab61069532f6eca34c3645d6b1782ac9614cc8d6db391` |
| `churrasco_familia` | `047ef2d19ab39c00da2f9e527cacaa76a610cec7e416179ecf5357cd8f2561ba` |
| `secao_pipoca` | `2f31f4dac85283ba69cea255896771796b996b325223c7d42f7cb818d4b5ee26` |
| `corpus_original` | `7f3d3526052dd4624e55d7d749c5fa9107e3a4ce880e1f3fc029e694fd78475a` |

Nota: `churrasco_familia` aparece nesta tabela pelo hash de `limpo/fase6/` (cópia
byte-idêntica), mas **não** foi gravado em `acentuado/fase6/` nesta sessão —
ficou para diff linha a linha na próxima sessão.

Pipeline da limpeza mínima:

1. Para cada um dos 13 aprovados, criar uma cópia de trabalho em
   `dados/embeddings/limpo/fase6/` e registrar o `sha256` dessa cópia.
   Nos 12 arquivos não derivados a cópia é byte-idêntica à fonte e tem o mesmo
   hash da seção 4; no `trabalho_e_projetos` a cópia já é a versão sem `CENA`.
2. Rodar a limpeza mínima **lendo de `limpo/fase6/`**, nunca de `original/`,
   e gravar o resultado em `dados/embeddings/acentuado/fase6/`.
3. Registrar no commit de limpeza os hashes das cópias de trabalho e dos
   arquivos acentuados.
4. Repetir a checagem de abertura no conjunto limpo. Se alguma abertura passar
   de 10%, rebalancear ou revisar antes do treino.

Hashes de controle:

| Arquivo | sha256 |
|---|---|
| `trabalho _e_projetos` (fonte, com `CENA`) | `fa3e3665a5a7591723fc48018b389521b6782667a53e371668774744be699f23` |
| `cenas_casa_rotina` (fonte, com `CENA`) | `c6324b7c685accadda7ea67843ce095f18d5b917c79e0a824307b55c647e08cb` |
| `cenas_casa_rotina` (cópia limpa, `revisar`) | `d8bc286359a047793e93d5e85dbfb896d51ded8ed107c7ce0905bafad9f81a8d` |
| `visitas_externas` (`revisar`) | `0c03e6d12702f54f226e543f82e54705631ae3aaf0b8e7f29a87016b05fcb7a9` |
| `recusas_eticas` (`revisar`) | `7ce60cc4f684914149497a7078dc56bfbdfef091f60c1699b91755c11f664639` |
| corpus histórico da fase 3 | `ef2c1c805f72f0bf22264878593daf0fdc0b386a47c5c5798c3235f82a17f53d` |

## 5. Arquivos em revisão

| Arquivo | Caminho real | Linhas | Palavras | Diálogo estrito | Achado | Status |
|---|---|---:|---:|---:|---|---|
| `cenas_casa_rotina` | `dados/embeddings/limpo/fase6/cenas_casa_rotina.txt` | 230 | 4.155 | 81 | 47 `CENA` removidos; abertura `você` 20/81 (24,7%); narração com lore de hardware (`hd do porão`, `roteador`, etc.) | revisar |
| `visitas_externas` | `dados/embeddings/original/cenas_cotidianas/visitas_externas` | 61 | 4.171 | 0 | 43/61 linhas começam com `Uma` (70,5%); 58 `processa/processou`; 17 `a casa`; template de lista | revisar |
| `recusas_eticas` | `dados/embeddings/original/cenas_cotidianas/recusas_eticas.txt` | 25 | 1.657 | 0 | 17/25 linhas começam com `Um/ Uma` (68,0%); 13 linhas marcadas para reescrita (estimativa); 3 linhas de rotina a mover/descartar; risco de molde “Um convidado pediu... Natacha recusou...” | revisar |

`cenas_casa_rotina` tem fonte de 277 linhas / 4.497 palavras e 47 cabeçalhos
`CENA`. Mesmo depois da limpeza, a abertura de fala dominante passou do limite e
a narração ainda repete o molde de hardware. Ele fica fora desta fase.

`visitas_externas` tem 22 linhas com dois-pontos, mas são falsos positivos de
prosa, não falas. O problema é estrutural: cada linha é uma variação de
`Uma ...` seguida de `Natacha processou ...`. Ele fica fora desta fase.

`recusas_eticas` é a única categoria de contraste ético do corpus, mas 17 das 25
linhas abrem com `Um/ Uma` e repetem a estrutura “pedido → recusa → alternativa”.
Com apenas 25 linhas, o risco de virar molde é alto. A decisão ética de cada cena
não muda; o que precisa mudar é a abertura.

A contagem de **13 linhas marcadas** para reescrita é uma **estimativa da revisão
manual**, não uma contagem verificada linha a linha. A medição de abertura é
17/25 (68,0%). Antes de reescrever, separar as **3 linhas de rotina** candidatas
— banheiro/velas, lista de presença e convite de churrasco (linhas 8, 10 e 11) —
para `casa_e_rotina` ou descarte. A cena da prima que quer ameaçar o vizinho
(linha 23) entra na reescrita por tom cruel. Depois da reescrita, o arquivo só
volta a `aprovado` se a checagem de abertura ficar abaixo do limite.

## 6. Fora da fase 6

| Arquivo | Linhas | Palavras | Critério de exclusão |
|---|---:|---:|---|
| `dados/embeddings/acentuado/corpus_natacha_acentuado.txt` | 3.417 | 164.373 | Corpus histórico da fase 3: cumpriu o papel de embeddings e de teste dos scripts de dedup, acento e pontuação; a forma é predominantemente narração de lista e não deve ser reescrita nem entrar no treino da fase 6. Fica congelado como artefato/fixture. |
| `dados/embeddings/original/corpus_natacha_220k.txt` | 11.983 | 221.538 | Expansão gerada em massa; serve para embeddings/técnico, não é voz curada para persona. |
| `dados/embeddings/original/corpus_opencode.txt` | 5.000 | 148.564 | Texto importado de fonte externa/técnica; não é voz da Natacha. |
| `dados/embeddings/original/corpus_wikipedia_dominio.txt` | 2.677 | 30.587 | Texto importado da Wikipédia; não é voz da Natacha. |
| `dados/embeddings/original/corpus_lstm_narrativo.txt` | 727 | 17.414 | Expansão/sobreposição de `corpus_natacha_casa_300`; narração de lista. |
| `dados/embeddings/original/corpus_lstm_auxiliar.txt` | 993 | 15.093 | Fragmentos de lista sem cena; não sustenta diálogo nem progressão narrativa. |
| `dados/embeddings/original/corpus_rnn_lstm.txt` | 97 | 2.066 | Resumo técnico/experimental; não é voz de persona. |
| `dados/embeddings/original/corpus_natacha_casa_300.txt` | 383 | 8.213 | Folha de fatos/lore da casa; voz fraca e narração de lista; usar como referência, não como treino. |
| `dados/embeddings/original/corpus_felix_62.txt` | 150 | 4.257 | Lore do Félix; útil como referência, fraco como voz. |
| `dados/embeddings/original/corpus_casa_expandida.txt` | 97 | 2.878 | Metáfora de hardware como narração; repete o mesmo problema do corpus histórico. |
| `dados/embeddings/original/natacha_corpus_ponte.txt` | 2.587 | 54.657 | Reserva: mistura diálogo e narração e precisaria de filtro por linha antes de entrar; não entra nesta fase. |
| `dados/embeddings/tecnico/corpus_tecnico.txt` | 118 | 2.297 | Texto declarativo técnico (C++, redes, sistemas), separado da persona; reservado para outra fase. |

## 7. Observações de molde e falsos positivos

- `não vou X, vou Y`: **0** em todos os 16 candidatos.
- `não vou`: 4 ocorrências nos 13 aprovados, todas em fala legítima, sem a
  construção `não vou X, vou Y`:
  - `emocional_e_ciencia`: 2;
  - `noite_de_musica`: 1;
  - `trabalho_e_projetos`: 1.
- `ignora`: 1 ocorrência bruta em `emocional_e_ciencia` (`o Félix, que dorme no
  tapete e ignora manual`), que é narração sobre o gato, não reação da Natacha.
  Nos demais aprovados, 0. O trecho foi conferido antes do treino e permanece.
- `emocional_e_ciencia` usa termos de hardware como cenário (`sala GPU`,
  `quarto RAM`, `cozinha CPU`), mas não usa a narração de lista
  `sala processa...`; a checagem no conjunto aprovado encontrou 0 ocorrências
  desse molde.
- `? não`: 1 ocorrência bruta em `trabalho_e_projetos`, entre o fim de um
  parágrafo e o início de outro (`... 80? 60?` / `Não importava...`). É falso
  positivo, não padrão de recusa.
- `cenas_casa_rotina`: `ignora` bruto aparece dentro de `ignorado`, mas é
  adjetivo, não reação; o bloqueio dele é a abertura `você` em 24,7% e a lore de
  hardware.
- `visitas_externas`: não tem fala estrita; o bloqueio é o template de linha
  `Uma ...` em 70,5% e a repetição de `processa/processou`.
- `recusas_eticas`: 17/25 linhas começam com `Um/ Uma`; não é o template de
  `visitas_externas`, mas é repetição suficiente para virar molde de recusa.
  Por isso foi movido para `revisar`; a reescrita deve variar apenas as
  aberturas, preservando a decisão ética de cada caso.

## 8. O que não foi feito

- O corpus histórico não foi alterado.
- Nenhum arquivo de `original/` foi reescrito.
- A reescrita das aberturas de `recusas_eticas` não foi feita.
- As 3 linhas de rotina de `recusas_eticas` ainda não foram movidas nem
  descartadas; a separação será feita na etapa de reescrita.
- A limpeza mínima dos 13 aprovados (acentos, maiúsculas e pontuação) ainda não
  foi executada nesta etapa.
- O holdout de validação ainda não foi materializado.
- O `README.md` ainda precisa receber a nota dizendo que o corpus histórico é da
  fase 3 e fica fora do treino da fase 6.
- Nenhum corpus foi aplicado. Este manifesto e o script de limpeza são o
  primeiro commit da fase 6.

### 8.1 Validação separada

Reservar **10% das cenas** (parágrafos) para validação, sem treinar nelas. O
split será determinístico, por `sha256` do texto normalizado, com seed fixa,
estratificado por modo (`diálogo` / `narrativa`) e por arquivo. O holdout será
gerado depois da limpeza, a partir de `acentuado/fase6/`, e terá hash registrado
no commit de limpeza. O holdout não será usado para ajustar o sampler nem para
escolher hiperparâmetros.

## 9. Próximo passo

1. Commit 1: este manifesto e o script `limpar_cenas_fase6.py`.
2. Commit 2: nota de fixture do corpus histórico no `README.md`.
3. Criar as cópias de trabalho em `limpo/fase6/`, registrar os hashes e rodar a
   limpeza mínima para `acentuado/fase6/`.
4. Repetir a checagem de abertura no conjunto limpo; se alguma abertura passar
   de 10%, rebalancear ou revisar.
5. Separar o holdout de 10% e só então treinar.
