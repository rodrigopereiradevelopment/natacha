# Corpus da fase 6 — manifesto

**Data:** 2026-11-19
**Estado:** revisão final; primeiro commit da fase 6. Nenhum corpus foi aplicado ou movido.
**Decisão:** o corpus histórico da fase 3 fica congelado como artefato/fixture e não entra no treino da fase 6. A fase 6 começa com os **12** arquivos aprovados abaixo; com a aprovação do `churrasco_familia` e da reescrita de `recusas_eticas` em 2026-11-21, são **14**.

## 1. Escopo

Esta seleção usa apenas textos autorais já existentes em `dados/embeddings/original/`.
Não há reescrita de cena nesta etapa. A única transformação feita foi a remoção dos
cabeçalhos `CENA N` de dois arquivos que vieram de lote:

- `trabalho _e_projetos.txt` (50 cabeçalhos removidos);
- `cenas_casa_rotina.txt` (47 cabeçalhos removidos).

O `trabalho _e_projetos.txt` foi aprovado usando a cópia limpa. O
`cenas_casa_rotina.txt`, o `recusas_eticas.txt` e o `visitas_externas` ficaram em
`revisar`.

Em **2026-11-20**, o `churrasco_familia.txt` foi separado em quatro arquivos
(cena de família, `agente_manus`, `codigo_cursor`, `licencas_sobrinhos`), porque o
arquivo registrado continha blocos de categorias diferentes. A partir dessa
separação, a fase 6 ficou com **12 aprovados**. Em **2026-11-21**, o
`churrasco_familia` foi aprovado e a fase voltou a **13**; no mesmo dia, a
reedição das aberturas de `recusas_eticas` foi aprovada e a fase chegou a **14**.
A receita da separação está na seção 4.3 e a da reescrita na seção 5.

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
| `secao_pipoca` | narrativa | `dados/embeddings/original/cenas_cotidianas/secao_pipoca.txt` | 50 | 5.490 | 0 | 0,0% | discurso indireto² | aprovado |
| `churrasco_familia` | narrativa | `dados/embeddings/rascunho/fase6/churrasco_familia.txt` | 34 | 3.555 | 0 | 0,0% | discurso indireto³ | aprovado |
| `recusas_eticas` | narrativa | `dados/embeddings/original/cenas_cotidianas/recusas_eticas_reeescrita.txt` | 22 | 1.510 | 0 | 0,0% | aberturas variadas⁴ | aprovado |
| `corpus_original` | misto | `dados/embeddings/original/corpus_original.txt` | 51 | 3.740 | 5 | 9,8% | `isso` 1/5 (20%, amostra pequena) | aprovado |
| **Total** | — | **14 arquivos** | **1.574** | **39.692** | **905** | **57,5%** | — | — |

> **Histórico (2026-11-19):** antes da separação, eram **13 arquivos / 1.568 linhas /
> 39.689 palavras / 905 falas (57,7%)**, incluindo `churrasco_familia` (50 linhas /
> 5.062 palavras). O número não foi apagado para manter o rastro da mudança.
>
> **Atualização (2026-11-21):** com o `churrasco_familia` aprovado na versão de
> 34 linhas / 3.555 palavras, o conjunto voltou a **13 arquivos / 1.552 linhas /
> 38.182 palavras / 905 falas (58,3%)**; com a reescrita de `recusas_eticas`
> (22 linhas / 1.510 palavras), chegou a **14 arquivos / 1.574 linhas /
> 39.692 palavras / 905 falas (57,5%)**.

¹ `aniversario_primeiro_neoronio` tem 5 linhas com falas entre aspas no meio da
prosa; por isso a contagem estrita dá 0.

² `almoco_domingo` e `secao_pipoca` usam discurso indireto ou fala embutida, não
linha de diálogo. A contagem estrita não mede a qualidade da cena nesses casos.

³ `churrasco_familia` é prosa narrativa com falas embutidas no parágrafo; por isso
a contagem estrita dá 0. Fica em `rascunho/fase6/`, fora de `acentuado/fase6/`.

⁴ `recusas_eticas_reeescrita.txt` é a versão com aberturas variadas e sem as 3
cenas de rotina; 22 parágrafos, 0 falas estritas. O texto original fica em
`recusas_eticas.txt` (25 parágrafos / 1.657 palavras).

O `trabalho_e_projetos` é o único derivado da tabela. A fonte é
`dados/embeddings/original/cenas_cotidianas/trabalho _e_projetos.txt`
(375 linhas, 4.303 palavras, 50 cabeçalhos `CENA`). A cópia usada tem 325 linhas
e 3.931 palavras, sem cabeçalhos. A receita de reprodução está na seção 4.1.

### 3.1 Mix de diálogo e narrativa

| Modo | Arquivos | Linhas | Palavras | Diálogo estrito | % diálogo no grupo | % das palavras do corpus |
|---|---:|---:|---:|---:|---:|---:|
| diálogo | 8 | 1.342 | 18.251 | 900 | 67,1% | 46,0% |
| misto | 1 | 51 | 3.740 | 5 | 9,8% | 9,4% |
| narrativa | 5 | 181 | 17.701 | 0 | 0,0% | 44,6% |
| **Total** | **14** | **1.574** | **39.692** | **905** | **57,5%** | **100,0%** |

A proporção de **57,5%** é de **linhas**, não de palavras. Em palavras, os cinco
arquivos narrativos somam **17.701 palavras (44,6%)** do corpus aprovado, contra
**18.251 palavras (46,0%)** dos oito arquivos de diálogo. O `corpus_original`
(misto) entra no pool narrativo para o sampler (seção 3.3).

Os seis candidatos com 0% de diálogo estrito eram: `aniversario_primeiro_neoronio`,
`almoco_domingo`, `churrasco_familia`, `secao_pipoca`, `recusas_eticas` e
`visitas_externas`. Desses, cinco ficaram aprovados como **narrativa**
(`aniversario_primeiro_neoronio`, `almoco_domingo`, `secao_pipoca`,
`churrasco_familia` e `recusas_eticas`) e um ficou em **revisar**
(`visitas_externas`).

### 3.2 Checagem de abertura no conjunto final

Além da checagem por arquivo, a abertura foi medida no conjunto dos **14 aprovados**:
1.574 linhas não vazias e 905 falas estritas. A abertura é a primeira palavra,
sem marcador de fala, em minúsculas. A medição foi repetida em **2026-11-21**,
depois da limpeza de acentuação, da entrada do `churrasco_familia` e da reescrita
de `recusas_eticas`.

| Abertura | Linhas (de 1.574) | % linhas | Falas (de 905) | % falas |
|---|---:|---:|---:|---:|
| `o` | 125 | 7,9% | 24 | 2,7% |
| `você` | 81 | 5,1% | 77 | 8,5% |
| `ele` | 79 | 5,0% | 51 | 5,6% |
| `a` | 71 | 4,5% | 21 | 2,3% |
| `não` | 65 | 4,1% | 60 | 6,6% |
| `então` | 60 | 3,8% | 60 | 6,6% |
| `Natacha` | 57 | 3,6% | 0 | 0,0% |
| `Rodrigo` | 54 | 3,4% | 0 | 0,0% |
| `Um` | 14 | 0,9% | 2 | 0,2% |
| `Uma` | 5 | 0,3% | 1 | 0,1% |

Nenhuma abertura passou de 10%. A maior abertura de linha é `o` (7,9%) e a maior
abertura de fala é `você` (8,5%). O item 4 da revisão está fechado para o conjunto
atual de 14 aprovados.

### 3.3 Política de mistura para o treino

Alvo: **50% das palavras de diálogo e 50% de narrativa** por época. Para este
alvo, `corpus_original` (misto) entra no pool narrativo, porque é prosa com
poucas falas em linha própria.

A mistura bruta atual (14 aprovados) é:

- diálogo: 18.251 palavras (46,0%);
- narrativa + misto: 21.441 palavras (54,0%).

O desvio é de **4,0 pontos percentuais** (46,0% de diálogo contra o alvo de 50%),
então o sampler precisa puxar o diálogo para cima. O sampler deve **reamostrar**,
não descartar arquivos: cada época retira aproximadamente metade das palavras do
pool de diálogo e metade do pool narrativo, proporcionalmente ao tamanho de cada
arquivo. A seed e as proporções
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
| `secao_pipoca` | `2f31f4dac85283ba69cea255896771796b996b325223c7d42f7cb818d4b5ee26` |
| `corpus_original` | `7f3d3526052dd4624e55d7d749c5fa9107e3a4ce880e1f3fc029e694fd78475a` |
| `recusas_eticas` (reescrita) | `f65df9ff58c85f2489b2c9b35eb49fb543b93b7d2a2edafbc2823a4fd1e319bc` |

`churrasco_familia` entrou depois, em 2026-11-21, e não passa por `limpo/` nem
por `acentuado/`; o hash da versão aprovada em `rascunho/fase6/` é
`4a0c04195b3f2d229bda3e5178e720ad2737ec326ef0f8e18d20122932662789` (seção 4.3).
`recusas_eticas` entrou como `recusas_eticas_reeescrita.txt`, em `original/`,
também fora de `acentuado/fase6/` (seção 5).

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
| `secao_pipoca` | `2f31f4dac85283ba69cea255896771796b996b325223c7d42f7cb818d4b5ee26` |
| `corpus_original` | `7f3d3526052dd4624e55d7d749c5fa9107e3a4ce880e1f3fc029e694fd78475a` |

Nota: `churrasco_familia` e `recusas_eticas` **não** aparecem nesta tabela
porque foram aprovados em 2026-11-21 a partir de `rascunho/fase6/` e de
`original/`, sem passar pela limpeza em `acentuado/fase6/`. Os hashes das versões
aprovadas estão nas seções 4.3 e 5.

### 4.3 Reprodutibilidade da separação do `churrasco_familia` (2026-11-20)

O arquivo registrado como `churrasco_familia` (`limpo/fase6/churrasco_familia.txt`,
sha256 `047ef2d19ab39c00da2f9e527cacaa76a610cec7e416179ecf5357cd8f2561ba`) continha
quatro blocos de categorias diferentes. Ele foi separado em quatro arquivos na pasta
de rascunho `dados/embeddings/rascunho/fase6/`:

| Bloco | Linhas brutas do fonte | Arquivo gerado | Linhas | Palavras | sha256 |
|---|---|---|---:|---:|---|
| Família (parte 1) + família (parte 2) | 1–49 e 81–99 | `churrasco_familia.txt` | 35 | 3.677 | `517a7d4ca0492652b09755619d73e9d522c2b499eee49bdff14feccb90bc2ddb` |
| Manus | 51–59 | `agente_manus.txt` | 5 | 494 | `f09c5347799a9115bcca8cbbaf423ae5407c4dff2a43020973e54229e4d18e1f` |
| Cursor | 61–69 | `codigo_cursor.txt` | 5 | 468 | `0ab2e0f5c7007dc0526016559c406c9fe34b83271a470f2bc94a7b8d66d34ee6` |
| Phi/TinyLlama | 71–79 | `licencas_sobrinhos.txt` | 5 | 423 | `5e01c6171c2fd1b860c6443662b59d876ec11c1264deb410fb3becc94263e288` |
| **Soma** | 1–99 | — | **50** | **5.062** | bate com o fonte |

**Revisão de 2026-11-20 (segunda etapa):** `churrasco_familia.txt` recebeu
correção manual pontual e acentuação mínima. As 12 linhas afetadas (29, 31, 35,
37, 41, 43, 45, 47, 49, 63, 65, 69) tiveram: `RAII`, `nó também`, `pinça`,
`cartório`, `tia-avó ELIZA`, `tio-avô Perceptron`, `XOR`, `tios-avós`,
`bisavô Turing`, `máquinas`, `propôs`, `imitação`, `avós`, e acentuação da lista
fechada (`não`, `Natacha`, `Rodrigo`, `Félix`, `também`, `café`, `memória`). As
linhas 63 (período do Manus) e 65 (fala do Qwen "ninguém precisou provar nada")
foram removidas; a linha 69 foi reescrita sem Manus/Cursor/sobrinhos. Personagens
Qwen/TinyLlama da foto (linha 67) foram mantidos. Resultado: **34 linhas /
3.552 palavras**, sha256
`e3a19cf39b2d2da0b1e0ba93aa9d679a348d6aae643f22cbba1ecf7b23765017`.

> **Nota de processo (2026-11-20):** a revisão acima foi **gravada e commitada
> (`2ce4958`) antes da aprovação do diff**. O diff completo (bruto → revisado) e a
> busca final de resíduos foram revisados **em 2026-11-20**, após o commit. O
> histórico não foi reescrito. Verificação feita: `no` → `nó` ocorre 1 vez (sentido
> de "nó de corda", linha 31); nenhuma preposição "no" foi alterada; nomes próprios
> e grafia dos personagens preservados; resíduos (`manus`, `cursor`, `phi`,
> `tataravo`, `pinca`, `cartorio`, `tambem`, `nao`, `imitacao`, `propos`,
> `maquinas`, `avos`, `avo`) = 0. Ocorrências de `RAII`, `ELIZA`, `Qwen`,
> `TinyLlama` e `Mistral` são formas corretas ou personagens legítimos da cena da
> foto, não resíduos. A cena da foto (linha 67) é a única com sobrinhos LLM e ainda
> liga o churrasco ao bloco de licenças — ponto registrado para a leitura de
> conteúdo.

**Nota (2026-11-20): churrasco_familia.txt (rascunho/fase6/)**

- Linha 67 revisada: removido TinyLlama (cena da foto passa a ter Qwen, Mistral, Grok, GPT e Gemini).
- Hash da versão revisada em `2ce4958`: `e3a19cf3...` (wc -w 3552)
- Hash da versão com a linha 67 alterada: `03ee72f2...` (wc -w 3555)
- Hash da versão com acentos, nomes e capitalização (2026-11-21): `4a0c0419...` (wc -w 3555; 34 linhas não vazias)
- Diff da linha 67 verificado: apenas linha 67 alterada.
- Revisão de 2026-11-21: 313 trocas aplicadas — 195 acentos, 52 nomes/siglas, 2 correções pontuais (`que dá para testar`, `parafusos à vista`), 3 `c++` → `C++` e 61 capitalizações de início de frase (inclui `Ninguém`). `fazer e deixar` foi mantido, como aprovado. `wc -w` e a contagem de linhas não vazias não mudaram.
- Status: **aprovado em 2026-11-21**; entra nos 13.
- Decisão (2026-11-21): TinyLlama/Phi ficam em `licencas_sobrinhos.txt` para **aproveitar depois**, no grupo de licenças; não entram na fase 6.

**Reprodutibilidade:** `rascunho/fase6/` fica **fora do git** (não versionado).
Os hashes `4a0c0419...` (versão atual, com acentos e capitalização) e
`03ee72f2...` (versão anterior, só com a linha 67 alterada) estão registrados
**apenas neste manifesto**; o arquivo em si não está no repositório. Quem
precisar reproduzir a linha 67 depende desta nota e do diff acima, não do
repositório.

A separação foi feita por **extração de intervalos de linhas** com um script
descartável em `/tmp`, lendo `limpo/fase6/churrasco_familia.txt`. Como o resultado
não foi versionado, a receita é: recorte as linhas brutas indicadas acima do
`sha256` `047ef2d1…`, junte as duas partes da família com uma linha em branco, e
confira se a soma fecha em 50 linhas / 5.062 palavras. O fonte **não** foi
sobrescrito e permanece intacto.

Os quatro arquivos ficam em `rascunho/fase6/`, **fora** de `limpo/` e de
`acentuado/`. Os três blocos de agente/código/licenças estão registrados na seção 6
como fora da fase 6.

Pipeline da limpeza mínima:

1. Para cada um dos 12 aprovados que passaram pela limpeza (o
   `churrasco_familia` foi aprovado depois, direto em `rascunho/fase6/`), criar
   uma cópia de trabalho em `dados/embeddings/limpo/fase6/` e registrar o
   `sha256` dessa cópia.
   Nos 11 arquivos não derivados a cópia é byte-idêntica à fonte e tem o mesmo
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
| `recusas_eticas` (fonte original) | `7ce60cc4f684914149497a7078dc56bfbdfef091f60c1699b91755c11f664639` |
| `recusas_eticas_reeescrita` (aprovado) | `f65df9ff58c85f2489b2c9b35eb49fb543b93b7d2a2edafbc2823a4fd1e319bc` |
| corpus histórico da fase 3 | `ef2c1c805f72f0bf22264878593daf0fdc0b386a47c5c5798c3235f82a17f53d` |

## 5. Arquivos em revisão

| Arquivo | Caminho real | Linhas | Palavras | Diálogo estrito | Achado | Status |
|---|---|---:|---:|---:|---|---|
| `cenas_casa_rotina` | `dados/embeddings/limpo/fase6/cenas_casa_rotina.txt` | 230 | 4.155 | 81 | 47 `CENA` removidos; abertura `você` 20/81 (24,7%); narração com lore de hardware (`hd do porão`, `roteador`, etc.) | revisar |
| `visitas_externas` | `dados/embeddings/original/cenas_cotidianas/visitas_externas` | 61 | 4.171 | 0 | 43/61 linhas começam com `Uma` (70,5%); 58 `processa/processou`; 17 `a casa`; template de lista | revisar |

`churrasco_familia` saiu desta tabela em 2026-11-21 (aprovado; seção 4.3).
`recusas_eticas` saiu desta tabela em 2026-11-21 (aprovado; seção 5).

`cenas_casa_rotina` tem fonte de 277 linhas / 4.497 palavras e 47 cabeçalhos
`CENA`. Mesmo depois da limpeza, a abertura de fala dominante passou do limite e
a narração ainda repete o molde de hardware. Ele fica fora desta fase.

`visitas_externas` tem 22 linhas com dois-pontos, mas são falsos positivos de
prosa, não falas. O problema é estrutural: cada linha é uma variação de
`Uma ...` seguida de `Natacha processou ...`. Ele fica fora desta fase.

`recusas_eticas` é a única categoria de contraste ético do corpus. A versão
original tinha 17 das 25 linhas abertas com `Um/ Uma` (68,0%) e 3 cenas de rotina
do Rodrigo (banheiro/velas, lista de presença, convite do churrasco).

**Reescrita aprovada em 2026-11-21:** `recusas_eticas_reeescrita.txt` tem
**22 parágrafos / 1.510 palavras**, hash `f65df9ff…`. Foram **19 aberturas
reescritas** (artigo, advérbio ou situação inicial — `Na festa`, `Mais tarde`,
`No cadastro`, `Em silêncio`, etc.), eliminando o molde `Um/ Uma`; as 3 cenas de
rotina foram removidas. A maior abertura do arquivo caiu de 68,0% para
**13,6%** (`um` 3/22) e, no conjunto de 14 aprovados, a checagem ficou em
**7,9%** (linha) e **8,5%** (fala).

`churrasco_familia` era um dos aprovados, mas em 2026-11-20 revelou-se um
compilado de blocos de categorias diferentes (agente, código, licenças) dentro de
uma cena de família. Foi separado (seção 4.3) e a parte da família ficou em
`rascunho/fase6/churrasco_familia.txt`. Na revisão de 2026-11-20 os erros de
texto foram corrigidos (`RAII`, `nó também`, `pinça`, `cartório`, `tia-avó ELIZA`,
`tio-avô Perceptron`, `XOR`, `tios-avós`, `bisavô Turing`, `máquinas`, `propôs`,
`imitação`, `avós`) e a acentuação mínima foi aplicada; o trecho do Qwen
(“a tarde tinha sido boa porque ninguém precisou provar nada”) e o período do
Manus na despedida foram removidos. Em 2026-11-21 recebeu acentos, nomes próprios
e capitalização (34 linhas / 3.555 palavras, hash `4a0c0419…`) e foi **aprovado**,
voltando aos 13 aprovados (e, com `recusas_eticas`, aos 14 no mesmo dia).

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
| `dados/embeddings/original/gigaverbo_fase6/gigaverbo_amostra.txt` | — | 10.000.111 | Amostra de língua geral do GigaVerbo (seed 42, filtro de forma 40-300 palavras). Multi-licença: monoHPLT=CC-BY-4.0, CrawlPT=ODC-BY-1.0, m-C4=ODC-BY-1.0, Bactrian-X=Apache-2.0, Wikipedia=CC-BY-SA-3.0, OSCAR-pt=CC-BY-4.0. Meta em `gigaverbo_amostra.meta.json` (hash `d372a4da...`). Reservado para expansão futura; não entra no treino da fase 6 atual. |
| `dados/embeddings/rascunho/fase6/agente_manus.txt` | 5 | 494 | Bloco do Manus separado de `churrasco_familia`; é cena de **agente autônomo/permissões**, não persona. Reservado para o grupo de agente. |
| `dados/embeddings/rascunho/fase6/codigo_cursor.txt` | 5 | 468 | Bloco do Cursor separado de `churrasco_familia`; é cena de **ferramenta de código**, não persona. Reservado para o grupo de código. |
| `dados/embeddings/rascunho/fase6/licencas_sobrinhos.txt` | 5 | 423 | Bloco Phi/TinyLlama separado de `churrasco_familia`; é cena de **licenças/open source**, não persona. Decisão de 2026-11-21: **aproveitar depois**, no grupo de licenças; não descartar. |

## 7. Observações de molde e falsos positivos

- `não vou X, vou Y`: **0** em todos os 16 candidatos.
- `não vou`: 4 ocorrências nos 14 aprovados (o `churrasco_familia` e o
  `recusas_eticas` não têm nenhuma), todas em fala legítima, sem a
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
- `recusas_eticas`: a versão original tinha 17/25 linhas abertas com
  `Um/ Uma`; a reescrita aprovada em 2026-11-21 variou as aberturas e removeu
  as 3 cenas de rotina (seção 5), reduzindo a maior abertura para 13,6%.

## 8. O que não foi feito

- O corpus histórico não foi alterado.
- Nenhum arquivo de `original/` foi sobrescrito; `recusas_eticas` ganhou uma
  versão nova, `recusas_eticas_reeescrita.txt` (seção 5).
- A reescrita das aberturas de `recusas_eticas` e a remoção das 3 cenas de
  rotina foram concluídas e aprovadas em 2026-11-21.
- Os erros de texto da cena de família foram corrigidos na revisão de 2026-11-20
  (seção 4.3) e a cena foi aprovada em 2026-11-21.
- O holdout de validação foi materializado em 2026-11-21 (seção 8.1).
- O treino pequeno de validação (Word2Vec + bigrama) foi executado em
  2026-11-21; nenhum treino definitivo da fase 6 foi feito.

### 8.1 Validação separada

Reservar **10% das cenas** (parágrafos) para validação, sem treinar nelas. O
split é determinístico, por `sha256` do texto normalizado, com seed fixa,
estratificado por modo (`diálogo` / `narrativa`) e por arquivo. O holdout não
será usado para ajustar o sampler nem para escolher hiperparâmetros.

**Materializado em 2026-11-21** com a seed `natacha-fase6-holdout-v1`:

- unidade: parágrafo (linha não vazia);
- cota: 10% por arquivo, arredondamento half-up;
- dentro do arquivo: alocação proporcional entre diálogo e narração, com no
  mínimo 1 parágrafo por célula não vazia;
- seleção: menores `sha256(seed + arquivo + texto normalizado)` de cada célula.

| Conjunto | Parágrafos | Palavras | % palavras | sha256 |
|---|---:|---:|---:|---|
| treino | 1.416 | 35.775 | 90,13% | `754946e38fc75574736b8268c4af8fa316aaec4addbafb0e34a8437d0217e987` |
| holdout | 158 | 3.917 | 9,87% | `adb86774dd7fc45966bef2860864fd1784bc5725f3489b5991f0288caddb1369` |
| **Total** | **1.574** | **39.692** | **100%** | — |

Composição do holdout: **92 parágrafos de diálogo e 66 de narração**; inclui 3
parágrafos do `churrasco_familia` e 2 do `recusas_eticas_reeescrita`. Cotas por
arquivo:

| Arquivo | Diálogo | Narração | Total |
|---|---:|---:|---:|
| `almoco_domingo` | 0 | 5 | 5 |
| `aniversario_primeiro_neoronio` | 0 | 3 | 3 |
| `casa_e_rotina` | 12 | 5 | 17 |
| `churrasco_familia` | 0 | 3 | 3 |
| `corpus_original` | 1 | 4 | 5 |
| `emocional_e_ciencia` | 22 | 9 | 31 |
| `eventos_e_aprendizado` | 11 | 5 | 16 |
| `festa_junina` | 5 | 2 | 7 |
| `natal` | 4 | 2 | 6 |
| `noite_da_leitura` | 7 | 4 | 11 |
| `noite_de_musica` | 9 | 5 | 14 |
| `recusas_eticas_reeescrita` | 0 | 2 | 2 |
| `secao_pipoca` | 0 | 5 | 5 |
| `trabalho_e_projetos` | 21 | 12 | 33 |
| **Total** | **92** | **66** | **158** |

Arquivos gerados em `dados/embeddings/holdout/fase6/`: `treino.txt`,
`holdout.txt`, `selecao.tsv` (lista completa com arquivo, linha, modo, palavras,
hash e split) e `resumo.txt`. Hash da lista:
`1da742c2452d4ec1eafb527dfa26c110f40e92e367a656a8ec29738e2906444b`. O
`treino.txt` é o texto plano; o sampler deve usar `selecao.tsv` para repor os
pools por arquivo e por modo.

**Validação do treino pequeno (2026-11-21):** o número **1.707,91** é a
perplexidade de um **bigrama add-1** avaliado no holdout pelo script
`scripts/treino/validar_holdout_fase6.py` (Python, não o modelo C++). O mesmo
script treina Word2Vec (`d=64`, `epochs=5`) com **1.529 tokens** de vocabulário e
mede **16,1% de OOV** no holdout. Nenhum dos dois números descreve a perplexidade
do Transformer em C++ (`main_train_eigen`). O Transformer C++ passou a ter
avaliação de perplexidade no holdout (`--eval-only`) e treinos de escala na
Fase 6; os números e hashes estão em
`docs/arquitetura/experimentos.md` e `docs/arquitetura/etapa2_persona_resultados.md`.
A geração continua incoerente — o pipeline está fechado, a qualidade de diálogo
não.

## 9. Próximo passo

1. Fechar o sampler 50/50 (reamostragem, sem descartar arquivos) e registrar a
   seed e as proporções efetivas no script de treino.
2. Rodar o treino definitivo da fase 6 sobre
   `dados/embeddings/holdout/fase6/treino.txt`, validando no `holdout.txt`.

O bloco TinyLlama foi decidido em 2026-11-21: aproveitar depois, no grupo de
licenças (seção 6).

**Nota (Dezembro/2026):** o pipeline do Transformer C++ foi validado em escala
com `treino_final.txt` e os artefatos registrados em
`docs/arquitetura/experimentos.md`. O sampler 50/50 descrito nesta seção
permanece como material de referência da fase 6; a qualidade de geração ainda
não foi atingida.

## 10. GigaVerbo — amostra de língua geral (2026-11-21)

Extraída uma amostra de **10.000.111 palavras** do dataset `TucanoBR/GigaVerbo`
(seed 42, shuffle buffer 1.000), filtrada apenas por forma (40–300 palavras,
sem URLs, listas numeradas, caixa alta excessiva). O texto original foi
preservado sem alteração.

| Item | Valor |
|---|---|
| Arquivo | `dados/embeddings/original/gigaverbo_fase6/gigaverbo_amostra.txt` |
| Meta | `gigaverbo_amostra.meta.json` |
| SHA256 | `d372a4dadef6ea7f494ed58beb9826e0f8a97fad6c9b08ea642f73bcd66516c4` |
| Palavras | 10.000.111 |
| Blocos | 65.567 |
| Exemplos lidos | 230.737 |
| Licença | multi: monoHPLT=CC-BY-4.0; CrawlPT=ODC-BY-1.0; m-C4=ODC-BY-1.0; Bactrian-X=Apache-2.0; Wikipedia=CC-BY-SA-3.0; OSCAR-pt=CC-BY-4.0 |

A amostra **não entra no treino da fase 6 atual** (seção 6). Serve para validação
do pipeline de extração e para expansão futura (50M+ palavras) se a etapa de
10M passar na validação de perplexidade.
