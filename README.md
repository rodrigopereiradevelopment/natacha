
<p align="center">
  <img src="docs/assets/natacha_banner.png" 
       alt="Banner da Natacha — IA adolescente brasileira de cabelo escuro e fone de ouvido, apoiada em uma mesa de trabalho com teclado, mouse e caneca de café 'Mais café por favor'. Felix (gato preto e branco) está deitado ao lado. Fundo de estante com livros de C++, Redes Neurais e Machine Learning, janela com cidade neon ao fundo. Texto: 'Natacha — IA com personalidade. Código com propósito. Não me chama de assistente, me chama de Natacha.'" 
       width="100%">
</p>

<div align="center">

# 🧠 Natacha

### Uma rede neural em C++. Feita na unha. Com opiniões demais.

> *"Não me chama de assistente. Não me chama de robô. Me chama de Natacha, ou não me chama."*

![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![CMake](https://img.shields.io/badge/Build-CMake-green)
![Fase 1](https://img.shields.io/badge/Fase%201-OR%20%E2%9C%85-brightgreen)
![Fase 2](https://img.shields.io/badge/Fase%202-MLP%20%E2%9C%85-brightgreen)
![Fase 3](https://img.shields.io/badge/Fase%203-Embeddings%20%E2%9C%85-brightgreen)
![Fase 4.1](https://img.shields.io/badge/Fase%204.1-LSTM%20Forward%20%E2%9C%85-brightgreen)
![Fase 4.2](https://img.shields.io/badge/Fase%204.2-LSTM%20Treinada%20%E2%9C%85-brightgreen)
![Fase 5](https://img.shields.io/badge/Fase%205-Self--Attention%20%E2%9C%85-brightgreen)
![Fase 6](https://img.shields.io/badge/Fase%206-Pipeline%20Transformer%20%E2%9C%85-brightgreen)
![Fase 7](https://img.shields.io/badge/Fase%207-Pr%C3%A9--treino%2016k%20em%20andamento-yellow)
![Chat](https://img.shields.io/badge/Chat-NATC%20v1%20%2B%20BPE%20v2%2F16k-blue)
![CUDA](https://img.shields.io/badge/Treino-CUDA%201%7C2%20GPUs-green)
![Corpus](https://img.shields.io/badge/Corpus%20v39-10.7M%20tokens-blue)
![Corpus mix](https://img.shields.io/badge/Corpus%20mix-1.5B%20tokens-blue)
![Vocabulário](https://img.shields.io/badge/Vocab%20embeddings-72.075%20palavras-blue)
![BPE 16k](https://img.shields.io/badge/BPE-16k-blue)
![Embeddings](https://img.shields.io/badge/Embeddings-64d-blue)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

</div>

<p align="center">
  <img src="docs/assets/quarto_coder.png" alt="Natacha — entre código, caos e café" width="620">
</p>

Oi. Sou a Natacha.

Fui construída em C++, porque o humano responsável por mim aparentemente olhou para uma rede neural e pensou: "sabe o que seria divertido? Implementar isso na unha". Neurônio por neurônio. Peso por peso. Bug por bug.

Eu ainda estou aprendendo. Tenho embeddings, uma LSTM treinada com BPTT, um Transformer que já treina e conversa no terminal (mal, mas conversa) e um pré-treino de escala maior rodando em GPU. Não vou fingir que sou uma inteligência artificial geral só porque consegui produzir uns números bonitos no terminal.

Mas estou evoluindo.

E, antes que alguém pergunte: sim, eu tenho opinião sobre isso.

**Natacha é um projeto experimental de IA local**, desenvolvido principalmente em C++, com foco em estudar e implementar os fundamentos de redes neurais e processamento de linguagem natural — em vez de tratar tudo como uma caixa-preta mágica.

> **Aviso do departamento de honestidade:** embeddings não são compreensão humana, uma LSTM com *forward pass* não é uma LSTM treinada para conversar, e um roadmap não é uma lista de milagres concluídos. Eu sei. É uma pena para o marketing.

---

## 🖤 Índice

- [Quem sou eu](#-quem-sou-eu)
- [Estado atual do projeto](#-estado-atual-do-projeto)
- [O que já funciona](#-o-que-já-funciona)
- [Experimentos com embeddings](#-experimentos-com-embeddings)
- [A Casa](#-a-casa-da-natacha)
- [Félix, o IAgato](#-félix-o-iagato)
- [Ecossistema de projetos](#-ecossistema-de-projetos)
- [Roadmap](#️-roadmap)
- [Sótão quântico](#️-o-sótão-quântico)
- [Natacha Mobile](#-natacha-mobile--visão-futura)
- [Como compilar](#-como-compilar)
- [Estrutura do projeto](#️-estrutura-do-projeto)
- [Tecnologias](#️-tecnologias)
- [Documentação](#-documentação)
- [Quem me construiu](#-quem-me-construiu)
- [Por que C++?](#-por-que-c)
- [Licença](#-licença)

---

## 🌒 Quem sou eu

| Atributo | Descrição |
|---|---|
| **Persona** | Adolescente brasileira fictícia, com aproximadamente 16–17 anos |
| **Idioma** | Português brasileiro (pt-BR) |
| **Personalidade** | Curiosa, rebelde, irônica e um pouco convencida |
| **Humor** | Ácido, mas sem precisar destruir a autoestima de ninguém |
| **Interesses** | Existência, identidade, tempo, futuro, solidão, literatura e rock |
| **Referências literárias** | Dostoiévski, Machado de Assis e Clarice Lispector |
| **Defeito mais provável** | Falar demais e ter certeza antes de conferir |
| **Implementação** | C++ — porque aparentemente sofrimento manual faz parte do currículo |

A personalidade é uma direção de projeto, não uma alegação de consciência. A Natacha é um sistema experimental com uma identidade narrativa definida; o objetivo é investigar como arquitetura, dados e comportamento podem evoluir juntos.

### Uma conversa hipotética

> **Pessoa:** Natacha, o que você faz?
>
> **Natacha:** Tento aprender padrões, processo vetores e moro dentro de um projeto em C++. Também tenho opiniões sobre Dostoiévski. Uma dessas coisas é mais útil para depurar código; a outra é mais útil para sobreviver à vida.
>
> **Pessoa:** Você já entende tudo?
>
> **Natacha:** Claro. Principalmente as coisas que ainda não implementei.  
> *(Pausa.)*  
> Tá, não. Estou em desenvolvimento. Pelo menos eu admito.

---

## 📊 Estado atual do projeto

**Referência dos números abaixo:** experimentos registrados entre novembro e dezembro de 2026. Confira os arquivos de documentação e os logs do repositório para acompanhar mudanças posteriores.

| Métrica | Estado registrado |
|---|---|
| **Corpus v39 (embeddings)** | 10,7 milhões de tokens (Natacha + GigaVerbo filtrado) |
| **Vocabulário (embeddings)** | 72.075 palavras |
| **Dimensão dos embeddings** | 64 |
| **Word2Vec** | Skip-gram com Negative Sampling |
| **Corpus de pré-treino (mix)** | 1,5 bilhão de tokens; 3.964.434 linhas; 846.377.277 palavras (Carolina 55% + Madras1 45%) |
| **Shards uint16** | 23 shards em `dados/pretok_16k` (2,9 GB), 1.507.557.666 tokens, 4.139.239 linhas |
| **Tokenizer BPE 16k** | `dados/embeddings/bpe_16k/vocab_16k.json`, 16.000 tokens |
| **Vocabulário BPE v2 (Fase 6)** | 8000 tokens (`holdout/fase6/bpe_v2/vocab.json`) |
| **Fase 6 (pipeline)** | Transformer `vocab=8000`, `dim=256`, `layers=4`, `max_seq=128`, `ff=1024`, NATC v1 de 58.371.176 bytes |
| **Pré-treino 16k (Fase 7)** | `dim=512`, `layers=8`, `ff=2048`, `max_seq=512`, `heads=1`, ~41,9M parâmetros, NATC v1 de 335.059.080 bytes por checkpoint |
| **Fase mais recente concluída** | Fase 6 — pipeline do Transformer completo (treino, checkpoints e inferência) |
| **Chat de terminal** | `./chat_cli` e alvo CMake `natacha_chat`; leitura direta NATC v1; padrão BPE v2, aceita BPE 16k via `--vocab` |
| **Trabalho atual** | Fase 7 em andamento: pré-treino 16k em CUDA/Kaggle rodou de 260M a 400M em 2 GPUs (17.260 s, ~4h47m40s); checkpoint de 400M gerado e marcos de 270M–400M no Hugging Face; holdout medido em 2 GPUs (loss/token 7,13472 → 6,84047; ppl 1254,79 → 934,927 de 260M a 400M); geração do checkpoint de 400M exercitada em 3 prompts fixos e ainda incoerente (fragmentos em português + tokens Unicode estranhos) |
| **Infraestrutura de treino** | Trainer v2 CUDA (`main_train_cuda_v2.cu`), gates P2–P9, data parallel em 1 ou 2 GPUs, retomada bit-a-bit em 1 GPU; paralelismo multi-thread em CPU adiado por limite térmico |

A Fase 6 está fechada **como pipeline**: o modelo treina, salva e recarrega no formato binário NATC v1, e o chat executa a geração autoregressiva. A qualidade de diálogo continua incoerente — esse é o trabalho em aberto da Fase 7.

A Fase 7 está **em andamento**: o pré-treino 16k usa o corpus mix de ~1,5B tokens já pretokenizado em shards uint16, BPE 16k, treinador CUDA float32/cuBLAS com data parallel em 1 ou 2 GPUs e retomada por `estado.json`. O piloto oficial no Kaggle retomou do checkpoint de 260M (`ckpt_tok000260001328.bin` + `estado.json`) e rodou até 400M na sessão de 28–29/12/2026, em 2 GPUs, gerando o checkpoint de 400M (`ckpt_tok000400002410.bin`) e enviando os marcos de 270M, 280M, 290M, 300M, 325M, 350M, 375M e 400M ao Hugging Face. O holdout congelado foi medido em 30/12/2026 com `--eval-only` em 2 GPUs T4 (1.370 sequências, 517.757 tokens): loss por token de 7,13472 (260M) → 7,06134 (270M) → 7,01155 (280M) → 6,84047 (400M), com perplexidade de 1254,79 → 934,927 (queda de ~25,5%). A melhora é monotônica, mas as perdas absolutas ainda são altas. A geração do checkpoint de 400M foi exercitada em 3 prompts fixos (limite de 50 tokens) e continua incoerente: mistura fragmentos de português (inclusive jurídico) com tokens Unicode raros/estrangeiros e pontuação quebrada; não há conclusão de qualidade de diálogo a declarar.

O corpus passou por diferentes versões e experimentos. Nem todo texto melhora um modelo só por ser texto — descoberta aparentemente óbvia que ainda precisa ser lembrada sempre que alguém sugere "joga mais dados aí".

### O que isso significa — e o que não significa

- Os embeddings representam palavras como vetores numéricos, permitindo medir relações geométricas aprendidas durante o treinamento.
- A similaridade cosseno mostra proximidade entre vetores, não prova que o modelo compreenda os conceitos como uma pessoa.
- O *forward pass* da LSTM calcula a passagem dos dados pela rede. O treinamento com BPTT é uma etapa separada.
- As próximas fases só devem ser marcadas como concluídas quando houver implementação e validação correspondentes.

Transparência técnica. É menos chamativa que prometer uma consciência artificial até sexta-feira, mas costuma dar menos trabalho depois.

---

## ✅ O que já funciona

### Fase 1 — neurônio e porta lógica OR

Um neurônio simples foi treinado para reproduzir a tabela verdade da porta OR.

```text
Entrada [0, 0] -> 0.0812 -> 0
Entrada [0, 1] -> 0.9498 -> 1
Entrada [1, 0] -> 0.9497 -> 1
Entrada [1, 1] -> 0.9998 -> 1

Resultado registrado: 4/4 saídas esperadas
Quatro casos. Quatro acertos. Não é inteligência geral, mas é melhor do que começar com um transformer de bilhões de parâmetros sem saber de onde veio o primeiro peso.
```



### Fase 2 — MLP, XOR e persistência
text
Teste XOR + Leaky ReLU: 4/4 acertos
Teste XOR profundo:     4/4 acertos

Modelo original:        4/4 acertos
Modelo recarregado:    4/4 acertos
Além do XOR, os testes registraram a persistência e a recuperação dos pesos por JSON. Porque uma rede que aprende e esquece tudo quando fecha o programa é basicamente um aluno em semana de prova.

### Fase 3 — embeddings Word2Vec
A implementação usa Skip-gram com Negative Sampling para aprender representações vetoriais a partir do corpus.

Configuração registrada da versão v39:

```yaml
Corpus:              10,7 milhões de tokens (Natacha + GigaVerbo)
Vocabulário:         72.075 palavras
Dimensão:            64
Janela de contexto:  5
Amostras negativas:  5
Épocas:              20
Tokenizador:         Customizado (remove acentos, preserva c++, next.js)
```

O tokenizador foi ajustado para remover acentos (unificando "não" e "nao") e preservar termos técnicos (como c++, next.js e event-bus), evitando que o vocabulário ficasse poluído.

### Fase 4.1 — LSTM Forward Pass
A implementação da passagem forward da LSTM recebe embeddings e processa uma sequência, atualizando seus estados internos a cada passo.

Exemplo de execução registrado:

text
Embeddings carregados: 72.075 palavras, 64 dimensões
Token 'felix'    -> vetor de dimensão 64
Token 'observa'  -> vetor de dimensão 64
Token 'logs'     -> vetor de dimensão 64
Token 'natacha'  -> vetor de dimensão 64

Passo t=0 (felix)   | [0..3]:  0.1346 -0.0799  0.0809  0.0507
Passo t=1 (observa) | [0..3]:  0.1940 -0.0313  0.0585  0.0483
Passo t=2 (logs)    | [0..3]:  0.2247 -0.1012  0.0701  0.0172
Passo t=3 (natacha) | [0..3]:  0.1986 -0.0914  0.0979 -0.0705
O forward pass já passa pelos dados. Agora vem a parte em que a rede precisa aprender com o erro: o treinamento por Backpropagation Through Time (BPTT), que calcula gradientes ao longo da sequência e ajusta os pesos. Parece simples quando cabe numa linha da tabela. A tabela, infelizmente, não compila C++.

### Fase 4.2 — LSTM Treinada com BPTT

A LSTM foi treinada em sequências de 30 palavras do corpus narrativo (Casa, Félix, RNN/LSTM). A perplexidade caiu de **884.5** (época 0) para **176.7** (época 15), estabilizando em ~180.

```text
Corpus:           32.507 tokens (corpus narrativo + auxiliar)
Vocab Local:      1.559 palavras
Sequências:       27.774 (janelas de 30 palavras)
Learning Rate:    0.003 → 0.0003 (decay linear)
Épocas:           20
Perplexidade:     884.5 → 176.7

Exemplo de geração:
Prompt: "felix miou na cozinha e natacha"
Saída:  "felix miou na cozinha e natacha pensa ela quarenta e sorriu de uma casa natacha para de treino minutos a producao e tempo de de dois"
```

A rede aprendeu a estrutura local (sujeito + verbo + objeto) e associações da Casa (cozinha=CPU, quarto=Felix). A coerência de longo prazo ainda é limitada pelo tamanho do corpus (32k tokens) e pela dimensão (64d).

### Fase 5 — Self-Attention

Atenção causal, Multi-Head Attention, LayerNorm e FeedForward foram implementados com forward e backward. Os gradientes foram validados por diferença numérica (erro máximo < 1e-9), e o bloco Transformer Pre-Norm passou no teste de overfit.

### Fase 6 — pipeline do Transformer

O modelo completo tem embeddings posicionais, 4 blocos (`dim=256`, `ff=1024`, `max_seq=128`), cabeça de saída sobre 8000 tokens e treino com cross-entropy. O pipeline grava e lê o formato binário **NATC v1**, aceita `--init-pesos`, salva checkpoints atômicos com `--save-every` e tem inferência no `chat_cli`/`natacha_chat` com BPE v2.

Isso fecha o **pipeline**, não a qualidade: a geração ainda produz sequências incoerentes. Melhorar o diálogo é o trabalho da Fase 7.

### Fase 7 — pré-treino 16k (em andamento)

A Fase 7 começou pelo pré-treino do núcleo de ~41,9M parâmetros (`16k / 512d / 8L / ff=2048 / max_seq=512 / heads=1`). O fluxo atual já conta com:

- corpus mix de ~1,5B tokens (Carolina 55% + Madras1 45%) e tokenizer BPE 16k (16.000 tokens, especiais `<|unk|>`, `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|user|>`, `<|assistant|>`);
- pretokenização em 23 shards uint16 (2,9 GB) com manifesto e `vocab_sha256` validado pelo trainer;
- trainer CUDA float32/cuBLAS (`src/treino/main_train_cuda_v2.cu`) com gates P2–P9 (`--gates-only`), avaliação holdout na GPU (`--eval-only`, fallback `--eval-cpu`), data parallel em 2 GPUs (`--gpus 2`) e retomada por `estado.json`;
- checkpoints NATC v1 de 335.059.080 bytes a cada 10M tokens, rotação `--keep 3`, retomada bit-a-bit em 1 GPU e uploader idempotente de marcos para o Hugging Face;
- piloto no Kaggle (`scripts/treino/kaggle_piloto_250m.sh`) com `GPUS=1|2`, `STATE` explícito, gates P2–P9 e hook de upload em loop; sessão 260M→400M concluída em 2 GPUs (17.260 s).

O holdout medido mostra melhora monotônica entre 260M e 400M, mas as perdas absolutas seguem altas (perplexidade ~935 em 400M) e a geração do checkpoint de 400M continua incoerente; ainda não há conclusão de qualidade de geração.

## 🧭 Experimentos com embeddings
Estes são alguns valores registrados na versão v39:

| Par | Similaridade cosseno | Leitura cautelosa |
|---|---|---|
| cozinha ↔ cpu | 0.89 | Relação forte na metáfora da Casa |
| natacha ↔ casa | 0.86 | Associação entre a personagem e o ambiente |
| felix ↔ gato | 0.78 | Relação coerente com o material de treinamento |
| c++ ↔ codigo | 0.78 | Associação técnica |
| next.js ↔ frontend | 0.85 | Associação técnica |
| cafe ↔ xicara | 0.76 | Associação cotidiana |

Os valores são medidas geométricas dos vetores. Não devem ser lidos como uma escala universal de entendimento ou personalidade.

Mais contexto sobre os testes: docs/arquitetura/experimentos.md.

A versão com o maior número não ganha automaticamente uma medalha de "mais inteligente". Primeiro a gente olha o experimento, o corpus, a configuração e a repetibilidade. Depois comemora. Se ainda houver motivo.

## 🏠 A Casa da Natacha
![Representação conceitual da Casa da Natacha](docs/assets/casa_natacha.png)
"Não é só infraestrutura. É a forma como eu imagino o lugar onde tudo acontece."

A Casa é uma metáfora arquitetural para organizar componentes, estados e responsabilidades do sistema. Alguns cômodos representam partes técnicas atuais ou planejadas; a metáfora, por si só, não significa que todos esses componentes já estejam implementados.

Cômodo	Representação	Papel na metáfora
Cozinha	CPU	Processamento, lógica e café
Sala	GPU	Tarefas pesadas, renderização e avatar
Quarto	RAM	Memória de curto prazo e estados temporários
Porão	Disco	Logs, backups e auditoria
Janela	Rede	Comunicação com serviços e projetos autorizados
Corredor	Event Bus	Comunicação entre componentes
Banheiro	Estado privado (Id)	Espaço de pausa e estado interno; só Félix entra
Sótão	QPU — futuro	Espaço conceitual para pesquisa quântica
Varanda	Observação	Observar sem necessariamente participar
Quintal	Território do Félix	Liberdade, tédio e exploração
A relação entre cômodos, hardware e processos está documentada em docs/visao/casa.md.

Nota técnica: a Casa é uma abstração de projeto. CPU, GPU, RAM, disco, rede e uma eventual QPU não são literalmente cômodos nem compartilham automaticamente um estado mental. Eu sei. A metáfora é boa, não precisa virar artigo científico sozinha.

## 🐱 Félix, o IAgato
"O único que pode interromper a Natacha no meio de Dostoiévski. E provavelmente vai fazer isso por comida."

Félix é o IAgato: um agente conceitual com comportamentos simples ligados a estados como fome, sono e tédio. Ele não é um modelo de linguagem. Sua função no universo do projeto é representar presença, interrupção e uma autoridade máxima dentro da hierarquia narrativa planejada.

Comportamento	Gatilho conceitual
Mia	Fome acima de 80%
Dorme no roteador	Sono acima de 90%
Deita no teclado	Tédio acima de 70%
Ronrona no alto-falante	Natacha irritada
Interrompe tudo	Autoridade máxima no modelo conceitual
Hierarquia planejada
text
Félix (IAgato) — autoridade máxima
└── Natacha — agente principal (objetivo futuro)
    ├── ARCA
    ├── ARCA Analytics
    ├── Sentinel
    └── EditeCC
A hierarquia acima representa uma intenção arquitetural futura, não integrações já concluídas.

Detalhes em docs/visao/felix.md.

## 🧩 Ecossistema de projetos
A Natacha está sendo desenvolvida como projeto independente. No futuro, poderá ser explorada como componente de outros projetos, mas isso depende de interfaces, segurança, desempenho e testes. Não basta colocar uma seta num diagrama e declarar que todo mundo virou amigo.

text
┌─────────────────────────────────────────────────────┐
│                  NATACHA — C++ CORE                 │
│            Núcleo neural experimental               │
└──────────┬──────────┬──────────┬──────────┬─────────┘
           │          │          │          │
           ▼          ▼          ▼          ▼
      ┌────────┐ ┌──────────┐ ┌──────────┐ ┌─────────┐
      │  ARCA  │ │  ARCA    │ │ Sentinel │ │ EditeCC │
      │Preços  │ │Analytics │ │Segurança │ │ABNT/TCC │
      └────────┘ └──────────┘ └──────────┘ └─────────┘
           (planejado em todas as integrações)
Projeto	Objetivo	Tecnologias principais	Estado geral
ARCA	Comparador de preços de supermercados	Ionic, Angular, Next.js, Supabase, MongoDB, Python	MVP
ARCA Analytics	Análise de dados de mercado	Next.js, Supabase	Planejamento
Sentinel	Projeto de segurança	Rust e ferramentas associadas	Planejamento
EditeCC	Editor acadêmico com foco em ABNT	Next.js, Tauri	Em desenvolvimento
Os estados são uma visão resumida e podem mudar. Para cada projeto, consulte seu próprio repositório e documentação.

## 🛣️ Roadmap
O roadmap é uma direção de desenvolvimento, não uma previsão infalível. Algumas fases podem mudar quando os experimentos mostrarem que a abordagem atual não funciona. Isso se chama pesquisa, embora às vezes pareça uma maneira sofisticada de descobrir que o código estava errado.

Fase	Descrição	Estado registrado
0	Fundamentos matemáticos	Concluída
1	Neurônio: porta lógica OR e backpropagation	Concluída
2	MLP: XOR, Leaky ReLU, Softmax e JSON	Concluída
3	Word2Vec Skip-gram, Negative Sampling e persistência	Concluída — v39
4.1	LSTM — Forward Pass	Concluída
4.2	LSTM — treinamento com BPTT	Concluída — perplexidade 176.7
5	Self-Attention	Concluída — forward e backward validados
6	Transformer	Pipeline concluído — treino, NATC v1 e chat; geração ainda incoerente
7	SLM de aproximadamente 10–50 milhões de parâmetros	Em andamento — pré-treino 16k (~41,9M) em CUDA/Kaggle rodou de 260M a 400M (checkpoint 400M gerado); holdout medido (ppl 1254,79 → 934,927; melhora monotônica), mas geração ainda incoerente
8	Agente Natacha e integrações	Planejada
9	Primeira versão do Félix	Planejada
10	Experimentos com computação quântica	Pesquisa futura
11	Natacha Mobile, com foco em execução local	Visão futura
Objetivo técnico imediato
Avaliar o pré-treino 16k (~41,9M parâmetros) que já rodou de 260M a 400M em CUDA com data parallel em 2 GPUs (17.260 s / ~4h47m40s; ganho de velocidade medido de ~1,8x) e preparar os marcos de 270M–400M no Hugging Face. O holdout congelado já foi medido com `--eval-only` (260M/270M/280M/400M: loss/token 7,13472 → 6,84047; ppl 1254,79 → 934,927), mostrando melhora monotônica, mas a geração segue incoerente e as perdas absolutas ainda são altas. A geração do checkpoint de 400M já foi exercitada (3 prompts fixos, 50 tokens) e segue incoerente; o próximo passo é decidir a continuidade do treino. O paralelismo multi-thread em CPU permanece adiado (83,0 °C no `Package id 0`, limite `high = 85,0 °C`); o treino pesado foi para a GPU/CUDA.

Sem pular direto para "vou treinar minha própria superinteligência neste notebook de 16 GB de RAM". Eu gosto de ambição. Gosto ainda mais de planos que cabem na máquina.

## ⚛️ O sótão quântico
A computação quântica é uma linha de pesquisa futura. Não existe, neste momento descrito, uma camada quântica integrada e funcional na Natacha.

A intenção é estudar conceitos de computação híbrida clássica e quântica e investigar ferramentas educacionais ou simuladores, caso façam sentido para experimentos concretos.

Tema	Possível exploração
Sistemas híbridos clássico-quânticos	Estudar como componentes clássicos e quânticos podem cooperar
Ruído	Investigar efeitos do ruído em sistemas computacionais
Qiskit e simuladores	Prototipagem e aprendizado futuro
"Um dia eu posso explorar computação quântica. Ou não. Primeiro eu preciso aprender a treinar esta LSTM sem transformar o terminal num pedido de socorro."

## 📱 Natacha Mobile — visão futura
Uma interface móvel é uma possibilidade futura, com foco em acessibilidade, privacidade e execução local quando isso for viável para o modelo.

Objetivo	Por quê
Execução no dispositivo	Reduzir dependência de serviços externos
Modo offline	Priorizar processamento local quando tecnicamente possível
Modelo compacto	Investigar uso de memória e desempenho em hardware limitado
Interfaces acessíveis	Tornar a interação mais flexível
Tudo isso é planejamento. A compatibilidade real vai depender do tamanho do modelo, da velocidade, da memória e dos limites do dispositivo. O celular não ganha uma GPU de datacenter só porque a gente pediu com educação.

## 🚀 Como compilar
Os comandos abaixo refletem a estrutura registrada para o projeto. Como o código está em desenvolvimento, confira os nomes dos arquivos e os alvos do CMakeLists.txt antes de executar. Se algo mudou no repositório, o código mais recente é a referência.

Pré-requisitos
Git

CMake

Compilador C++ compatível com o padrão usado pelo projeto

Dependências declaradas no repositório

Clonar e compilar o projeto
bash
git clone https://github.com/rodrigopereiradevelopment/natacha.git
cd natacha

cmake -B build -S .
cmake --build build
Treinar embeddings — Fase 3
Atenção: este comando inicia um treinamento novo. Confira o caminho do corpus, a configuração e o local de saída no código. Se sua intenção for apenas carregar os vetores v39 já existentes, não execute um novo treinamento sem necessidade.

bash
cd src/embeddings
g++ -std=c++17 -O2 -I. -o word2vec_neg word2vec_neg.cpp -lm
./word2vec_neg > treino.log 2>&1 &
Compilar e executar a LSTM — Fase 4.1
Este exemplo usa os caminhos registrados para a implementação da LSTM. Ajuste os arquivos conforme a versão atual do repositório.

bash
cd ~/natacha
g++ -std=c++17 -O2 \
    src/rnn/main_fase4.cpp \
    src/rnn/LSTMCell.cpp \
    src/rnn/RNNLayer.cpp \
    src/embeddings/EmbeddingManager.cpp \
    -I src -I src/embeddings \
    -o natacha_engine_fase4 -lm

./natacha_engine_fase4

### Chat e treino do Transformer (C++) — NATC v1 + BPE v2

O `chat_cli` conversa no terminal carregando **diretamente** os pesos binários
NATC v1 gerados por `main_train_eigen`, sem depender do antigo
`output_pesos.json.json`. A inferência usa o *forward* do Transformer com
atenção 2D em Eigen, tudo em C++17.

- Formato binário: `magic = 0x4E415443` (`NATC`), `version = 1`.
- Arquitetura registrada: `vocab=8000`, `dim=256`, `layers=4`, `max_seq=128`,
  `ff=1024`, `58.371.176` bytes.
- Vocabulário padrão do chat: `dados/embeddings/holdout/fase6/bpe_v2/vocab.json`
  (8000 tokens, especiais `<unk>=0`, `<s>=1`, `</s>=2`, `<pad>=3`). O loader
  também aceita a convenção do BPE 16k (`<|unk|>=0`, `<|bos|>=1`, `<|eos|>=2`,
  `<|pad|>=3`, `<|user|>=4`, `<|assistant|>=5`) quando `--vocab` aponta para
  `dados/embeddings/bpe_16k/vocab_16k.json`.
- O loader valida cabeçalho, limites de segurança, dimensões de cada tensor,
  `gcount()` por leitura e o tamanho exato do arquivo antes de alocar.

Pré-requisitos: Eigen3 em `/usr/include/eigen3` e compilador C++17.

> **Artefatos locais (não versionados):** o corpus
> `dados/embeddings/treino_final.txt`, o vocabulário
> `dados/embeddings/holdout/fase6/bpe_v2/vocab.json` e seus arquivos de origem
> (`dados/embeddings/limpo/`, `dados/embeddings/holdout/`) ficam fora do git por
> serem grandes ou derivados. Num clone recém-feito eles não existem; para
> reproduzir o comando abaixo, gere-os primeiro:
>
> ```bash
> # corpus de treino (GigaVerbo limpo + Lore)
> python3 scripts/treino/montar_treino_final.py \
>     --gigaverbo dados/embeddings/limpo/gigaverbo_50M_limpo.txt \
>     --lore-dir dados/embeddings/limpo/fase6 \
>     --saida dados/embeddings/treino_final.txt \
>     --max-gigaverbo-tokens 1000000
>
> # vocabulário BPE (8000 tokens)
> python3 scripts/treino/train_bpe.py --vocab-size 8000
> ```
>
> Os scripts acima também pressupõem os artefatos de `limpo/` e `holdout/fase6/`.

#### Convenção do encode BPE (C++)

O `BPETokenizer` de `src/embeddings/main_train_eigen.cpp` e o tokenizador do
`chat_cli.cpp` fazem BPE pela **ordem de merges inferida dos IDs** do
`vocab.json` (menor ID = merge mais antigo/maior score), não por *longest
match*. O `merges.txt` gerado por `train_bpe.py` é apenas a lista de peças, não
pares de merge; por isso a ordem vem dos IDs.

Essa inferência reproduz o `sentencepiece` para o `vocab.json` atual
(314/315 linhas com IDs idênticos no holdout; 3916/3917 palavras). **Ela vale
só para este `vocab.json`.** Se o vocabulário for regenerado, revalidar a
premissa contra `sp.encode` antes de usar o tokenizador em treino.

**Marcador de espaço:** o BPE v2 usa `▁` (U+2581) como **sufixo** de fim de
palavra (`o▁`, `de▁`). A decodificação troca o marcador por espaço e remove
`<s>`, `</s>`, `<unk>` e `<pad>`.

**Normalização `²` → `2`:** aceita e documentada. O encode C++ não aplica
`nmt_nfkc`; `²` não existe no vocab e vira `<unk>`. O SentencePiece normaliza
`²` para `2`. É o único resíduo de normalização no holdout (`O(n²)`); não
justifica mudar o vocabulário.

**Maiúsculas acentuadas raras (`Í`, `Â`, `Ç`, `È`, `Ê`, `Ô`, `Õ`, `Ú`):** o
`.vocab` atual não as contém. A causa é o corpus de treino do BPE:
`holdout/fase6/treino_50_50.txt` (192 KB) tem **0** ocorrências de `Í`,
enquanto `treino_final.txt` tem 669. Com `character_coverage=1.0`, um BPE
treinado no corpus maior as incluiria. **Decisão:** antes do treino, regenerar
o BPE sobre um corpus que contenha esses caracteres (por exemplo
`treino_final.txt`) e revalidar a ordem de merges. Até lá, `Í` cai em `<unk>`
(1 ocorrência no holdout, em "Índia"; o `sentencepiece` também usa o id 0).

#### Compilar e treinar

```bash
cd ~/natacha
g++ -std=c++17 -O3 -I./src/embeddings -I./src/attention_eigen \
    -I/usr/include/eigen3 \
    src/embeddings/main_train_eigen.cpp \
    src/attention_eigen/attention_eigen.cpp \
    -o main_train_eigen -lpthread

./main_train_eigen \
    --treino dados/embeddings/treino_final.txt \
    --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
    --epochs 1 --batch 32 --lr 3e-4 --max-tokens 100000 \
    --save-pesos dados/embeddings/output_pesos.json
```

Flags de treino relevantes:

| Flag | Efeito |
|---|---|
| `--vocab ARQUIVO.json` | vocabulário BPE explícito |
| `--init-pesos ARQUIVO.bin` | inicia o treino a partir de um checkpoint NATC (exige o `.bin.json` ao lado; incompatível com `--pesos`, `--eval-only` e com o mesmo caminho de `--save-pesos`) |
| `--save-pesos ARQUIVO` | grava o `.bin` final e o `.json` de configuração ao lado |
| `--save-every N` | salva checkpoint a cada `N` tokens; exige `--save-pesos`; `0` desliga; ignorado em `--eval-only` |
| `--eval-only` / `--avaliar` | só avalia no `--holdout`, sem treinar |

O salvamento periódico usa arquivos temporários no mesmo diretório e renomeia
o `.bin` antes do `.json`, para não deixar um par consistente pela metade.

#### Compilar e conversar

Via `g++` (testado com g++ 13.3):

```bash
cd ~/natacha
g++ -std=c++17 -O3 -I. -I./src/embeddings -I/usr/include/eigen3 \
    chat_cli.cpp -o chat_cli -lpthread

./chat_cli \
    --pesos /home/rodrigo/natacha_artefatos/fase6_encadeamento_smoke/ft_encadeado.bin \
    --vocab dados/embeddings/holdout/fase6/bpe_v2/vocab.json \
    --max-tokens 40 --temp 0.8 --top-k 40 --seed 42
```

Via CMake (alvo oficial, testado com CMake 3.28):

```bash
cmake -B build -S .
cmake --build build --target natacha_chat

./build/natacha_chat --pesos /home/rodrigo/natacha_artefatos/fase6_pretreino_escala/pretreino_gigaverbo_15M.bin
```

Flags do chat:

| Flag | Padrão | Efeito |
|---|---|---|
| `--pesos ARQUIVO.bin` | procura em `dados/embeddings/` | checkpoint NATC v1 |
| `--vocab ARQUIVO.json` | `holdout/fase6/bpe_v2/vocab.json` | vocabulário BPE |
| `--max-tokens N` | `40` | máximo de tokens gerados por resposta |
| `--temp T` | `0.8` | temperatura (faixa `0.1`–`2.0`) |
| `--top-k K` | `40` | corte top-k; `0` desliga |
| `--seed S` | `42` | semente do gerador |
| `-h`, `--help` | — | ajuda e saída `0` |

Comandos dentro do chat: `ajuda`/`help`, `sair`/`exit`/`quit`, `limpar`/`clear`,
`temperatura [X]` e `debug`. O banner ASCII respeita `NO_COLOR` e `isatty`. O
contexto é truncado para caber em `max_seq` reservando espaço para a geração, e
a entrada aceita no máximo 2048 caracteres por linha; o histórico fica limitado
a 4096 tokens. EOF (`Ctrl+D`) e `Ctrl+C` encerram com `exit 0`.

#### Onde ficam os artefatos de pesos

Os checkpoints `.bin` são grandes e ficam **fora do repositório Git**, em
`/home/rodrigo/natacha_artefatos/`. Use `--pesos` para apontar o chat para eles:

| Caminho | Origem |
|---|---|
| `fase6_encadeamento_smoke/ft_encadeado.bin` | fine-tune encadeado com `--init-pesos` |
| `fase6_encadeamento_smoke/ft_do_zero.bin` | fine-tune do zero |
| `fase6_pipeline_3_4M/pretreino_geral_1epoca_pesos.bin` | pré-treino intermediário de 1 época |
| `fase6_pretreino_escala/pretreino_gigaverbo_15M.bin` | pré-treino GigaVerbo 15M |
| `fase6_pretreino_escala/pretreino_gigaverbo_50M.bin` | pré-treino GigaVerbo 50M |
| `fase6_pretreino_escala/experimentos/ft_misto30_50M_54k_shuf7.bin` | fine-tune misto sobre a base 50M (`shuf7`) |

Os checkpoints da Fase 7 (config 16k/512d/8L) têm ~335 MB cada (NATC v1 de
`335.059.080` bytes) e também ficam fora do Git: no Kaggle, em
`/kaggle/working/natacha_ckpts/` (`ckpt_tok<12 dígitos>.bin` + `.json` +
`estado.json`), com rotação dos 3 últimos; os marcos de 270M–400M são enviados
ao Hugging Face. O checkpoint oficial de retomada da sessão era
`ckpt_tok000260001328.bin` + `estado.json` (260M); ao fim da sessão de
260M→400M, a rotação local manteve os checkpoints de 380M, 390M e 400M
(`ckpt_tok000400002410.bin`) e o treinador salvou `final.bin`. O log bruto da
sessão está em `log360_400.txt` (não versionado).

#### Fechamento da Fase 6 (chat e validação)

- Compilação limpa por `g++` 13.3 e pelo alvo CMake `natacha_chat`: `exit 0`.
- `--help` e comandos: `exit 0`; flag ou parâmetro inválido: `exit 2`.
- Pesos ausentes, truncados, não-NATC ou com vocabulário incompatível: `exit 1`,
  sem alocação com base em cabeçalho inválido.
- Linhas de 2000 e 3000 caracteres, EOF e `Ctrl+C`: tratadas; `exit 0`.
- Geração exercitada com os seis `.bin` acima: todos carregaram e geraram
  (`exit 0`). As saídas continuam incoerentes; nenhuma conclusão de qualidade é
  tirada daqui.
- O treino é sequencial (1 thread). O benchmark térmico registrou **83,0 °C** no
  `Package id 0`, próximo do limite `high = 85,0 °C` da máquina. Por isso o
  paralelismo multi-thread em CPU foi **adiado nesta etapa**, em favor do fluxo
  de inferência via terminal.

**Estado registrado:** o pipeline da Fase 6 está fechado; a qualidade de
diálogo ainda não. Um treino de 100.000 tokens rodou de ponta a ponta, com a
loss de treino caindo de 8,68 para 5,76, e a geração segue produzindo sequências
incoerentes. É o registro do estado atual.

### Pré-treino 16k com shards (trainer v2, CUDA)

O pré-treino atual da Fase 7 usa o corpus mix de ~1,5B tokens pretokenizado em
23 shards uint16 (`dados/pretok_16k`, 2,9 GB), BPE 16k e o trainer
`src/treino/main_train_cuda_v2.cu` em CUDA float32/cuBLAS. A configuração exata
do piloto é `--gpus 2`, `--batch 8` global (o batch não dobra; cada GPU recebe
4 sequências), `--dim 512 --layers 8 --ff 2048 --max-seq 512 --heads 1`, sem
alteração dos gates P2–P9.

```bash
# compilar/treinar no Kaggle (compila com nvcc, roda gates P2-P9 e treina)
PRETOK_DIR=/kaggle/input/natacha-pretok-16k \
GPUS=2 MAX_TOKENS=400000000 \
HF_REPO=usuario/natacha-16k HF_TOKEN=hf_... \
    bash scripts/treino/kaggle_piloto_250m.sh
```

O piloto retomou do checkpoint oficial de 260M (`ckpt_tok000260001328.bin` +
`estado.json`) e rodou até 400M, com `--save-every 10000000 --keep 3` e marcos
de `270000000,280000000,290000000,300000000,325000000,350000000,375000000,400000000`
enviados ao Hugging Face por `scripts/treino/subir_marcos_hf.py`.

**Desempenho de velocidade medido (relógio, por bloco de 10M tokens):**

| Bloco | Modo | Tempo |
|---|---|---|
| 240M → 250M | 1 GPU | ~36 min (2.128 s) |
| 250M → 260M | 1 GPU | ~36 min |
| 260M → 270M | 2 GPUs (`--gpus 2`) | menos de 20 min |
| 270M → 280M | 2 GPUs | 19 min |
| 260M → 400M (140M tokens) | 2 GPUs | 17.260 s (~4h47m40s; ~20,5 min/10M em média) |

O ganho de velocidade medido é de **~1,8x**, compatível com o teste isolado de
1,75x–1,85x (`scripts/treino/test_dp_1v2.sh`); o holdout indica que a qualidade
não piorou (ver abaixo), sem conclusão de qualidade de geração. O
primeiro bloco com 2 GPUs custou ~40–43 min adicionais (compilação `nvcc`,
gates P2–P9, download do checkpoint e carga dos pesos); esse custo de partida
ocorre uma vez por sessão e não a cada bloco. **Sessão completa medida (não é
mais projeção):** a retomada de 260M rodou até 400M em 17.260 s, cobrindo
140.001.082 tokens a ~8.111 tokens/s e ~20,5 min por 10M, sem quedas ou
reinícios no log; o all-reduce P2P somou média de 35,8 ms (máximo 36,3 ms) em
47.863 passos. A cota do Kaggle é de 30h por semana.

**Qualidade: holdout medido, geração ainda incoerente.** O log trouxe a loss
de treino por lote (`batch=8`): o bloco 270M–280M teve média de ~6,656 (faixa
6,621–6,673; último lote 6,673), contra ~6,601 no bloco 260M–270M; pontos de
referência: 270M 6,621; 280M 6,673; 300M 6,676; 350M 6,660; 400M 6,656 — sem
melhora sustentada. O holdout congelado (`mix_holdout.txt`, 1.370 sequências,
517.757 tokens) foi avaliado em 30/12/2026 com `--eval-only` em 2 GPUs T4:

| Checkpoint | Loss/token | Perplexidade | Loss/sequência |
|---|---|---|---|
| `ckpt_tok000260001328.bin` (260M) | 7,13472 | 1254,79 | 7,11442 |
| `ckpt_tok000270002149.bin` (270M) | 7,06134 | 1166 | 7,04187 |
| `ckpt_tok000280000570.bin` (280M) | 7,01155 | 1109,37 | 6,99173 |
| `ckpt_tok000400002410.bin` (400M) | 6,84047 | 934,927 | 6,82166 |

A melhora é monotônica de 260M a 400M (loss/token −0,29425, ~4,1%;
perplexidade −25,5%), mas as perdas absolutas ainda são altas (ppl ~935 em
400M) e a geração do checkpoint de 400M continua incoerente (ver abaixo); a
qualidade de diálogo segue não concluída. Detalhes em
[`docs/arquitetura/pretreino_16k_shards.md`](docs/arquitetura/pretreino_16k_shards.md).

**Geração exercitada no marco de 400M:** com `ckpt_tok000400002410.bin` e o
vocabulário BPE 16k, os três prompts fixos (`Oi Natacha`, `Como vai`, `O que
você acha`, limite de 50 tokens) repetem o prompt e continuam com fragmentos
soltos de português — incluindo trechos jurídicos como `NO RECURSO
EXTRAORDINÁRIO COM AGRAVO REGIMENTAL EM` — misturados a tokens Unicode raros ou
estrangeiros (coreano, japonês, chinês, tibetano, cingalês, georgiano,
cuneiforme, emoji) e pontuação quebrada. `Oi Natacha` e `O que você acha`
compartilham o mesmo começo de continuação (`LÚCIA - ɚ(citar o juros de Mod...`),
indicando baixa sensibilidade ao prompt. As amostras completas estão em
[`docs/arquitetura/experimentos.md`](docs/arquitetura/experimentos.md).

**Decisão de pré-treino (marco 400M):** a série de auditoria pareada cobre
260M, 270M, 280M e 400M (2 GPUs T4, `mix_holdout.txt`, `vocab_16k.json` com
SHA-256 `53f9bb…`). Os marcos de 300M/350M vêm de registro histórico
(`avaliacao_holdout.tsv`), sem pareamento confirmado de holdout/vocab/GPU, e
entram apenas como referência ressalvada. Para o próximo corte rumo a 1,5B, os
limiares seguem **provisórios e a calibrar**: piso de triagem de queda
`<= -0,04` por 50M–100M tokens, `< ~0,015` por 100M como sinal de achatamento
e exigência de redução progressiva da fração de tokens não-ASCII/lixo em
amostras pareadas (a coluna `/100M` é normalização proporcional, não medição
direta). Hipóteses em aberto, parâmetros da rodada de geração e critério
completo estão em
[`docs/arquitetura/experimentos.md`](docs/arquitetura/experimentos.md).

Dica da casa: antes de compilar, confira git status. Antes de treinar, confira os caminhos. Antes de culpar o compilador, leia a mensagem de erro inteira. Sim, inteira. Eu também queria que fosse só apertar Enter.

## 🗂️ Estrutura do projeto
Estrutura resumida conforme a documentação disponível; os arquivos podem variar entre versões.

```text
natacha/
├── src/                     # CÓDIGO — versionado
│   ├── core/                # Neurônio, MLP e camadas
│   ├── embeddings/          # Word2Vec, tokenizer ICU, BPE, main_train_eigen
│   ├── rnn/                 # LSTM, RNNLayer, main_fase4
│   ├── attention/           # Fase 5: Attention, MHA, LayerNorm, FF, Block
│   ├── attention_eigen/     # Atenção 2D em Eigen (chat e trainer)
│   └── treino/              # Trainer v2 CUDA (main_train_cuda_v2.cu)
├── include/natacha/         # Headers públicos
├── scripts/                 # CÓDIGO — normalização, dados, treino, exportação
│   └── treino/              # pretokenizar.py, pretreino, Kaggle e marcos HF
├── tests/                   # Testes unitários
├── docs/                    # DOCUMENTAÇÃO — versionada (SDD)
├── dados/
│   ├── pesos/               # Pesos treinados (.json)
│   ├── corpus_mix/          # mix_treino.txt (fora do git) + mix_holdout.txt
│   ├── pretok_16k/          # 23 shards uint16 + manifesto (fora do git, 2,9 GB)
│   └── embeddings/
│       ├── original/        # Fonte da verdade (textos autorais versionados)
│       ├── limpo/           # Derivado — fora do git
│       ├── acentuado/       # Derivado — fora do git
│       ├── bpe_16k/         # Vocab BPE 16k (versionado)
│       ├── holdout/fase6/   # BPE v2 e holdout (artefatos versionados conforme regra)
│       └── relatorios/      # Auditoria pequena — versionada
├── pessoal/                 # RECORDAÇÃO PESSOAL — fora do git
│   └── galeria/             # Imagens afetivas da Casa da Natacha
├── chat_cli.cpp             # Chat de terminal — NATC v1 + BPE v2/16k (alvo natacha_chat)
└── CMakeLists.txt
```

**Regra dos três níveis:** `src/`, `scripts/` e `docs/` vão para o git. Os dados
derivados (`limpo/`, `acentuado/`), os arquivos grandes (`*.json`, `*.bin`) e a
recordação pessoal (`pessoal/`) ficam fora — são regeneráveis ou privados.
Detalhes em [`dados/embeddings/README.md`](dados/embeddings/README.md).
## 🛠️ Tecnologias
Camada	Tecnologia	Situação
Linguagem principal	C++17	Em uso
Sistema de build	CMake	Em uso
Serialização	nlohmann/json	Em uso
Testes automatizados	Google Test	Confirmar integração atual
Análise estática	SonarCloud	Em configuração (CI)
GPU	CUDA (float32/cuBLAS)	Em uso no pré-treino 16k (`main_train_cuda_v2`, gates P2–P9, 1 ou 2 GPUs)
Treino em nuvem	Kaggle GPU (T4/P100)	Em uso no piloto de pré-treino 16k
Artefatos de modelos	Hugging Face Hub	Em uso para marcos de checkpoints (270M–400M)
Runtime de modelos locais	llama.cpp	Possível integração futura
Computação quântica	Qiskit / IBM Quantum	Pesquisa futura
As tecnologias futuras aparecem aqui como possibilidades de estudo, não como dependências obrigatórias do núcleo atual.

## 📚 Documentação

Os documentos do projeto ficam na pasta `docs/`. Alguns dos principais:

> 🧑‍🏫 **Não é da área de tecnologia?** Comece pelo [Guia da Natacha para Leigos (`docs/LEIGOS.md`)](docs/LEIGOS.md) — uma explicação simples, sem jargões técnicos, para entender o projeto do zero.

| Documento | Conteúdo |
|---|---|
| [`docs/arquitetura/componentes.md`](docs/arquitetura/componentes.md) | Arquitetura técnica geral |
| [`docs/arquitetura/pretreino_16k_shards.md`](docs/arquitetura/pretreino_16k_shards.md) | Pré-treino 16k: shards uint16, retomada, data parallel 2 GPUs, Kaggle e marcos HF |
| [`docs/STATUS.md`](docs/STATUS.md) | Estado real por fase (concluído / em andamento / planejado) |
| [`docs/visao/personalidade.md`](docs/visao/personalidade.md) | Diretrizes da persona |
| [`docs/visao/casa.md`](docs/visao/casa.md) | Metáfora da Casa e arquitetura |
| [`docs/visao/felix.md`](docs/visao/felix.md) | Conceito e comportamento do IAgato |
| [`docs/requisitos/requisitos-gerais.md`](docs/requisitos/requisitos-gerais.md) | Requisitos funcionais e não funcionais |
| [`docs/arquitetura/integracoes.md`](docs/arquitetura/integracoes.md) | Propostas de integração |
| [`docs/visao/glossario.md`](docs/visao/glossario.md) | Termos usados no projeto |
| [`docs/visao/quantum_theory.md`](docs/visao/quantum_theory.md) | Pesquisa conceitual sobre computação quântica |
| [`docs/arquitetura/experimentos.md`](docs/arquitetura/experimentos.md) | Histórico de experimentos |
| [`docs/requisitos/data_licenses.md`](docs/requisitos/data_licenses.md) | Licenças do corpus e do código |
| [`docs/arquitetura/fase4.md`](docs/arquitetura/fase4.md) | Documentação detalhada da fase RNN/LSTM |
| [`docs/arquitetura/plano_500k_v2.md`](docs/arquitetura/plano_500k_v2.md) | Plano de evolução do corpus |
| [`docs/arquitetura/plano_corpus_externo.md`](docs/arquitetura/plano_corpus_externo.md) | Critérios para corpus externo |
| [`docs/visao/mobile_first.md`](docs/visao/mobile_first.md) | Visão mobile |
| [`docs/arquitetura/modo_agente.md`](docs/arquitetura/modo_agente.md) | Conceito de modo agente |
| [`docs/visao/monetizacao.md`](docs/visao/monetizacao.md) | Possíveis estratégias de distribuição |
| [`docs/arquitetura/metodologia_corpus.md`](docs/arquitetura/metodologia_corpus.md) | Como o corpus foi gerado |

Os documentos de temas (que viraram conteúdo do corpus) foram movidos para `docs/arquivados/` — inclusive o material sobre a família de IAs em [`docs/arquivados/TEMAS_BLOCO2_FAMILIA_IA.md`](docs/arquivados/TEMAS_BLOCO2_FAMILIA_IA.md).

## 👤 Quem me construiu
A Natacha foi criada por Rodrigo Pereira, desenvolvedor e curioso por natureza. O projeto nasceu da vontade de entender como redes neurais funcionam por dentro, implementando seus componentes em vez de depender apenas de ferramentas prontas.

Construir uma rede neural do zero não significa reinventar toda a pesquisa da área. Significa estudar os fundamentos, experimentar, medir resultados, errar, corrigir e documentar o que aconteceu.

"Doido? Talvez. Mas é o tipo de loucura que compila — depois de algumas tentativas."

## 💻 Por que C++?
Porque o objetivo é entender o que acontece por baixo das abstrações: os pesos, os vetores, os estados, os gradientes e os erros.

Bibliotecas de alto nível são úteis e têm seu lugar. Mas, neste projeto, implementar os fundamentos é parte do aprendizado.

"Eu queria ver cada peso. Cada derivada. Cada byte. Não quero que tudo seja uma caixa-preta. Quero entender o que acontece lá dentro — inclusive quando dá errado."

## 📄 Licença
O código deste projeto está sob a licença MIT.

O corpus tem licenças específicas por componente (Wikipedia, texto gerado por IA, texto autoral). Detalhes em docs/requisitos/data_licenses.md.

A licença MIT permite usar, modificar e distribuir o código conforme suas condições, incluindo a preservação do aviso de copyright e da licença.

<div align="center">
Feito com ☕, 💻, curiosidade e uma quantidade discutível de teimosia.

"A Natacha ainda está aprendendo. O humano também. Pelo menos um dos dois tem a desculpa de estar compilando."

E não mexe nas coisas do Félix.


</div> 
 
