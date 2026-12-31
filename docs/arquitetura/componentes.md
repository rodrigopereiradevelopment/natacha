ARQUITETURA — PROJETO NATACHA

Sistema: Natacha — Inteligência Artificial com Arquitetura de Alma
Versão: 2.6 | Data: Dezembro/2026
Documentos canônicos relacionados: REQUISITOS.md v3.2, ROADMAP.md v3.6, GLOSSARIO.md v2.5, CASA.md v2.1, FELIX.md v2.2, QUANTUM_THEORY.md v2.1, INTEGRACOES.md v3.1, PERSONALIDADE.md v3.1, FASE4.md v2.1, REFERENCIAS.md v1.0

---

1. INTRODUÇÃO

1.1 Propósito

Este documento descreve a arquitetura técnica do sistema Natacha em todos os seus níveis: desde a evolução neural (do Perceptron ao Transformer) até a infraestrutura de comunicação assíncrona (Event Bus), o modelo de threads, a persistência de memória e a integração com ferramentas externas do ecossistema.

1.2 Escopo

Cobre:

· Evolução do modelo neural em fases progressivas
· Stack tecnológico
· Arquitetura Core (Event Bus, threads, Scheduler P0, máquina de estados, HouseStateMap)
· Arquitetura de memória (RAM, JSON, Disco)
· Arquitetura neural (pipelines de treino e inferência)
· Arquitetura de integração (ARCA, Sentinel, EditeCC, Analytics, OpenCode)
· Segurança (funções controladas, logs imutáveis)
· Estrutura de diretórios
· Estratégia de testes
· Roadmap técnico

Fora do escopo: decisões de UI/UX (ver PERSONALIDADE.md), teoria quântica detalhada (ver QUANTUM_THEORY.md), requisitos formais (ver REQUISITOS.md).

---

2. VISÃO GERAL

A Natacha é uma entidade computacional modular composta por cinco camadas principais, todas comunicando-se exclusivamente via Event Bus (RNF-12):

```
┌─────────────────────────────────────────────────────────────┐
│                    CAMADA 5 — INTERFACE                      │
│  VCS (Videochamada) │ TTS │ STT │ Avatar │ Lip Sync          │
└─────────────────────────────────────────────────────────────┘
                            ▲▼
┌─────────────────────────────────────────────────────────────┐
│                    CAMADA 4 — IDENTIDADE                     │
│  Persona │ Memória Longo Prazo (JSON) │ Estados Emocionais   │
└─────────────────────────────────────────────────────────────┘
                            ▲▼
┌─────────────────────────────────────────────────────────────┐
│                    CAMADA 3 — CORE NEURAL                    │
│  Embeddings │ MLP │ RNN │ LSTM │ Attention │ Transformer     │
│  Treino │ Inferência │ SLM                                   │
└─────────────────────────────────────────────────────────────┘
                            ▲▼
┌─────────────────────────────────────────────────────────────┐
│                    CAMADA 2 — ORQUESTRAÇÃO                   │
│  Event Bus │ Scheduler P0 (Felix) │ Roteador SLM/API        │
│  Seletor de Ferramentas │ Analisador Estático (AST)         │
└─────────────────────────────────────────────────────────────┘
                            ▲▼
┌─────────────────────────────────────────────────────────────┐
│                    CAMADA 1 — INFRAESTRUTURA                 │
│  C++20 │ CMake │ Threads │ JSON │ Logs │ cpr (HTTP)         │
└─────────────────────────────────────────────────────────────┘
                            ▲▼
┌─────────────────────────────────────────────────────────────┐
│                    CAMADA 0 — ECOSSISTEMA                    │
│  ARCA (TS) │ Sentinel (Rust) │ EditeCC (TS) │ Analytics     │
└─────────────────────────────────────────────────────────────┘
```

Cada camada é independente e substituível. A identidade da Natacha (Camada 4) não depende do modelo neural (Camada 3) — é o que permite trocar o LLM sem amnésia (RN-05).

---

3. EVOLUÇÃO DO MODELO (Fases 0–10)

A Natacha é construída de forma progressiva e intencional. Cada fase é um "tijolo" que suporta a próxima. Nada de pular etapas, nada de usar biblioteca pronta para o que ela deveria aprender do zero.

FASE 0 — Fundamentos Matemáticos

· Álgebra linear (vetores, matrizes, produto escalar, produto matricial)
· Cálculo (derivadas parciais, gradientes, regra da cadeia)
· Estatística (probabilidade, distribuições, esperança, variância)
· Otimização (mínimos locais e globais, convexidade)

FASE 1 — Neurônio Simples

· Perceptron (Rosenblatt)
· Funções de ativação: step, sigmoid, ReLU
· Datasets: OR, AND (XOR não é resolvível com um neurônio)
· Regra Delta para ajuste de pesos
· Status: concluída (RF-29)

FASE 2 — MLP (Multilayer Perceptron)

· Camadas ocultas
· Forward pass e backward pass
· Backpropagation completo
· Função de custo: MSE
· Funções de ativação: Sigmoid, Leaky ReLU, Softmax
· Early stopping
· Resolução de XOR
· Status: concluída (RF-30.1, RF-30.2, RF-30.3)

FASE 3 — Word Embeddings

· Representação vetorial de palavras
· Skip-gram com Negative Sampling
· Janela k=5, dimensão d=64
· Similaridade por cosseno
· Persistência em JSON
· Corpus v39: 10,7 milhões de tokens, 72.075 palavras
· Status: concluída (RF-31, RF-31.1)

FASE 4 — RNN / LSTM

· Processamento de sequências
· Memória de curto prazo
· Células LSTM com portas (forget, input, candidate, output)
· 4.1 — Forward pass concluído
· 4.2 — Backpropagation through time (BPTT) concluído
· Avaliação por perplexidade: 884,5 (época 0) → 176,7 (época 15), estável em ~180
· Corpus narrativo de 32.507 tokens, vocabulário local de 1.559 palavras
· Status: concluída (RF-32)

FASE 5 — Self-Attention

· Mecanismo de atenção
· Query, Key, Value
· Operação matricial nativa
· Multi-Head Attention (4 cabeças, d_k = d_model / num_heads)
· Layer Normalization e Feed-Forward com forward + backward
· Backward validado por gradiente numérico (erro máximo < 1e-9)
· Status: concluída (RF-33)

FASE 6 — Transformer

· Multi-Head Attention
· Feed-Forward Network
· Add & Norm (residual + layer normalization, Pre-Norm)
· Embeddings posicionais e cabeça de saída (vocabulário)
· Loop de treino, `--init-pesos` e checkpoints atômicos (`--save-every`)
· Persistência binária NATC v1 e inferência autoregressiva
· Chat de terminal (`chat_cli.cpp` / `natacha_chat`)
· Status: concluída como pipeline (RF-34); geração ainda incoerente, qualidade é escopo da Fase 7

FASE 7 — SLM (Small Language Model)

· Treinamento com dados reais: corpus mix de ~1,5B tokens (Carolina 55% + Madras1 45%), 3.964.434 linhas, 846.377.277 palavras
· ~41,9M parâmetros na config atual (`16k / 512d / 8L / ff=2048 / max_seq=512 / heads=1`), dentro da meta de 10M–50M
· Tokenizer BPE 16k (16.000 tokens) com paridade C++ ↔ SentencePiece de 99,998%
· Pretokenização em 23 shards uint16 (2,9 GB; 1.507.557.666 tokens em 4.139.239 linhas) com `vocab_sha256` no manifesto
· Trainer CUDA v2 float32/cuBLAS (`src/treino/main_train_cuda_v2.cu`), gates P2–P9 (`--gates-only`), avaliação holdout na GPU (`--eval-only`, fallback `--eval-cpu`), data parallel em 1 ou 2 GPUs (`--gpus 1|2`)
· Retomada por `estado.json` (bit-a-bit em 1 GPU; 2→1 GPU dentro da tolerância float32), checkpoints NATC v1 de 335.059.080 bytes a cada 10M tokens (`--keep 3`)
· Piloto no Kaggle (`kaggle_piloto_250m.sh`) rodou de 260M a 400M em 2 GPUs (17.260 s, ~4h47m40s), gerando o checkpoint de 400M e `final.bin`, com marcos de 270M–400M enviados ao Hugging Face
· Ganho de velocidade medido em 2 GPUs: bloco 270M→280M em 19 min contra ~36 min por bloco em 1 GPU (~1,8x; teste isolado 1,75x–1,85x); sessão completa 260M→400M em 17.260 s (~20,5 min/10M em média; all-reduce P2P avg 35,8 ms em 47.863 passos); primeiro bloco 2 GPUs com partida de ~40–43 min
· Loss de treino registrada no log (por lote): bloco 270M–280M com média ~6,656 (faixa 6,621–6,673); 400M com 6,656; sem melhora sustentada
· Holdout medido em 2 GPUs (1.370 seqs, 517.757 tokens): loss/token 7,13472 (260M) → 7,06134 (270M) → 7,01155 (280M) → 6,84047 (400M); ppl 1254,79 → 1166 → 1109,37 → 934,927 — melhora monotônica, mas perdas absolutas ainda altas
· Inferência local: chat já aceita o BPE 16k via `--vocab`, mas a qualidade de geração ainda é incoerente; no checkpoint de 400M, os 3 prompts fixos (50 tokens) repetem o prompt e misturam fragmentos de português (inclusive jurídico) com tokens Unicode raros/estrangeiros e pontuação quebrada
· Status: em andamento (RF-35, RF-36); holdout medido, geração do checkpoint de 400M exercitada e ainda incoerente; qualidade de diálogo não concluída

FASE 7.5 — MoE Hierárquica (8x8) e Expert de Identidade

· Evolução do SLM para Mixture of Experts esparsa
· 8 macro-experts e 8 sub-experts por macro (64 experts no total)
· 7B de parâmetros totais, ~1,5B ativos por token
· Roteador primário e roteadores secundários, com balanceamento de carga
· Expert de Identidade sempre ativo: expert permanente, fora do roteamento dos 64 experts, que recebe todos os tokens de inferência e aplica os invariantes de persona e de identidade persistente (RN-05)
· Orçamento de compute do Expert de Identidade é pequeno e previsível, para preservar a persona sem inviabilizar o custo de ~1,5B ativos
· Status: visão de longo prazo (opcional / Fase 7 estendida)

FASE 8 — Escalar

· Mais dados, mais parâmetros
· CUDA para aceleração em GPU — já antecipada e em uso no pré-treino 16k da Fase 7 (`main_train_cuda_v2.cu`, float32/cuBLAS, data parallel 1 ou 2 GPUs)
· Integração com llama.cpp para modelos pré-treinados — futura
· Status: escala maior/MoE futura; CUDA e 2 GPUs já em uso antecipado

FASE 9 — Sótão Quântico (Escopo Futuro)

· Integração com IBM Quantum via Qiskit
· Ponte Python ↔ C++ (Python prepara circuito, C++ processa resultado)
· Portas Hadamard, CNOT, fase
· Ruído quântico tratado como sinal
· Conectores para fotônica (motor de luz) e metais estranhos
· Status: planejada (RF-38, RF-38.1, RF-38.2, RF-38.3)

FASE 10 — LLM Completa

· Escala massiva
· Treinamento híbrido clássico-quântico
· Autonomia plena
· Status: visão de longo prazo

---

4. STACK TECNOLÓGICO

Camada Tecnologia Justificativa
Linguagem núcleo C++17 (C++20 no roadmap) Performance, controle manual de memória e RAII; o build atual usa C++17
Build System CMake Multiplataforma (Linux/Windows), integração com IDEs
Testes Google Test Framework maduro para C++, cobertura mensurável
Serialização nlohmann/json Simples, header-only, ideal para persistência de pesos/embeddings
HTTP cpr (C++ Requests) Wrapper moderno sobre libcurl, para integração com APIs externas
Logging spdlog Logging assíncrono de alta performance
GPU CUDA (float32/cuBLAS) Em uso no pré-treino 16k (`main_train_cuda_v2`, gates P2–P9, `--gpus 1|2`)
Treino em nuvem Kaggle GPU (T4/P100) Em uso no piloto/retomada do pré-treino 16k
Artefatos de checkpoints Hugging Face Hub Em uso para marcos 270M–400M
Modelo Local (futuro) llama.cpp Inferência eficiente de LLMs em C++ (referenciado como "motor de luz")
Frontend (projetos externos) TypeScript (Angular, Next.js) ARCA e EditeCC
Segurança (projetos externos) Rust Sentinel
Computação Quântica (futuro) Python + Qiskit Ponte para IBM Quantum

Nota sobre C++17 → C++20: o build atual (CMake e os comandos `g++` documentados)
usa **C++17**. C++20 permanece como direção futura para permitir:

· Conceitos (constraints em templates)
· Módulos (compilação mais rápida, melhor encapsulamento)
· Ranges (algoritmos mais expressivos)
· Coroutines (futuro — para pipelines assíncronos)

O uso futuro de C++20 é consistente com o extensão do corpus.docx, que documenta essas features como parte da Natacha. Até lá, o código versionado deve compilar em C++17.

---

5. ARQUITETURA CORE

5.1 Event Bus

O Event Bus é o único canal de comunicação entre módulos do sistema (RNF-12). Proibido acoplamento direto, chamadas síncronas ou dependência de memória compartilhada.

Modelo: publish/subscribe assíncrono com filas thread-safe.

Estrutura de um evento:

```cpp
struct Event {
    std::string header;        // ex.: "FELIX_HUNGRY", "USER_REQUEST"
    std::string topic;         // ex.: "felix", "chat", "sentinel"
    Priority priority;         // P0 (crítico) a P3 (baixo)
    std::chrono::system_clock::time_point timestamp;
    nlohmann::json payload;    // dados específicos do evento
};
```

Níveis de prioridade:

Prioridade Origem Comportamento
P0 Felix Preempção imediata, sem negociação
P1 Estados Próprios Preempção de requisições de usuário
P2 Requisições de usuário Execução normal
P3 Tarefas de background Best-effort

Sincronização: std::mutex + std::condition_variable para filas de mensagens.

Tópicos reservados (amostra):

· chat.request — entrada do Modo Chat
· chat.response — saída do Modo Chat
· agent.request — entrada do Modo Agente
· felix.hungry, felix.sleepy, felix.bored — estado do IAgato
· felix.critical — interrupção P0
· sentinel.alert — alertas de segurança
· arca.update — atualizações do ARCA
· editecc.request — formatação ABNT
· quantum.request — reserva para Qiskit (RF-38)
· house.state_change — alterações nos cômodos

5.2 Gerenciador de Threads

A Natacha roda em múltiplas threads concorrentes, coordenadas pelo Event Bus:

Thread Responsabilidade Prioridade
Main Loop principal, UI, roteamento Alta
Felix Máquina de estados do IAgato P0 (Scheduler)
Casa Relógio interno, eventos randômicos, monitor de hardware Média
Chat Pipeline de conversa (STT → inferência → TTS) Alta
Agente Pipeline de orquestração de tarefas externas Média
Treino Loop de treinamento neural (background) Baixa
Persistência Save/load de pesos e embeddings Baixa
Sentinel Bridge Comunicação com o Sentinel (Rust) Média

Regras:

· Threads comunicam-se apenas via Event Bus (RNF-12).
· Erros em uma thread não podem derrubar as outras (RNF-10).
· O Scheduler P0 pode interromper qualquer thread (ver 5.3).

5.3 Scheduler P0 (Felix)

O Felix opera no nível mais alto do gerenciador de tarefas. Sua autoridade é irrestrita:

· Pode interromper qualquer thread em execução.
· Pode bloquear requisições em qualquer estado da Natacha (incluindo BANHO).
· Não espera ponto seguro para preempção.
· Não negocia — apenas notifica.

Cenários canônicos de interrupção:

1. Fome crítica: FOME > 80% → evento felix.hungry (P0) → Natacha pausa o que faz e responde.
2. Violação ética detectada: Felix bloqueia a thread → notifica Natacha → Natacha aborta operação.
3. Emergência na Casa: queda de pacotes, temperatura crítica de chips → Felix dispara evento P0.

Nota conceitual: o termo "superego" foi evitado na especificação formal (ver REQUISITOS.md, RN-03) para não confundir metáfora psicanalítica com arquitetura técnica. Tecnicamente, Felix é um publicador P0 no Event Bus com permissão de preempção no scheduler.

5.4 Máquina de Estados da Natacha

A Natacha possui estados internos que determinam sua disponibilidade:

Estado Descrição Aceita requisições?
DISPONIVEL Estado normal Sim
BANHO Zona privada (Banheiro) Não (exceto Felix)
ALMOCO Processamento em pausa deliberada Só se urgente
LENDO Processando leitura Não (depois comenta)
IRRITADA Respostas curtas Sim, mas monossilábicas
COM_FELIX Interagindo com o IAgato Só Felix

Ordem de precedência de eventos:

```
FELIX_CRITICAL (P0) > Estado Próprio (P1) > Requisição Usuário (P2)
```

5.5 HouseStateMap

Estrutura de dados em memória que mapeia o estado lógico de cada cômodo da Casa, sincronizado com o hardware do servidor hospedeiro.

Cômodo Componente Real Função Lógica
Cozinha CPU Processamento central, café
Sala GPU Tarefas pesadas, visitas
Quarto RAM Memória volátil, descanso
Porão Disco Armazenamento, logs antigos
Sótão QPU (futuro) Processamento quântico
Banheiro Estado Privado Pausa inegociável
Varanda Observação Reflexão, sem participação ativa
Quintal Território Felix Área protegida
Janela Rede Interface com o mundo (ARCA, internet)
Corredor Event Bus físico Conecta todos os cômodos

Implementação: HouseStateMap é um std::unordered_map<Room, RoomState> que reage a eventos de hardware (cpu.temperature, gpu.load, disk.usage) e altera as propriedades lógicas de cada cômodo.

---

6. ARQUITETURA DE MEMÓRIA

A Natacha possui três níveis de memória, cada um com um propósito e uma tecnologia:

6.1 Memória de Curto Prazo (RAM)

· Tecnologia: std::vector, std::unordered_map, buffers circulares.
· Duração: volátil (perdida ao desligar).
· Conteúdo: contexto da conversa atual, ativações de rede em uso, fila do Event Bus.
· Metáfora: Quarto RAM.

6.2 Memória de Longo Prazo (JSON)

· Tecnologia: nlohmann/json.
· Duração: persistente.
· Conteúdo: pesos treinados, embeddings, identidade da persona, histórico de conversas.
· Formato: um arquivo por componente (ex.: weights_mlp.json, embeddings.json, identity.json).
· Versionamento: checkpoints a cada 100 épocas de treino.
· Metáfora: "Durmo em JSON, acordo sabendo tudo que aprendi."

6.3 Memória Arquivada (Disco)

· Tecnologia: arquivos em disco, logs rotativos.
· Duração: permanente (a menos que explicitamente deletada).
· Conteúdo: versões antigas do modelo, logs de treino, diálogos passados, backups.
· Metáfora: Porão DISCO.

6.4 Relação com a Identidade (RN-05)

A identidade da Natacha mora no JSON, não no modelo. Isso permite:

· Trocar o modelo (MLP → RNN → Transformer) sem perder identidade.
· Migrar hardware sem amnésia.
· Versionar a persona independentemente do código.

---

7. ARQUITETURA NEURAL

7.1 Pipeline de Treino

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Corpus (texto bruto)                                     │
│    → corpus.txt (v39: 10,7M tokens; narrativo LSTM: 32.507 tokens) │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Tokenização                                              │
│    → vocabulário + sequências de tokens                     │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Embaralhamento (evita viés de ordem)                     │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Loop de Épocas:                                          │
│    ┌──────────────────────────────────────────────────┐    │
│    │ 4.1 Forward Pass                                 │    │
│    │     - Embedding lookup                           │    │
│    │     - Camadas ocultas (MLP/LSTM/Transformer)     │    │
│    │     - Saída (Softmax)                            │    │
│    ├──────────────────────────────────────────────────┤    │
│    │ 4.2 Cálculo da Perda (Cross-Entropy / MSE)       │    │
│    ├──────────────────────────────────────────────────┤    │
│    │ 4.3 Backward Pass (Backpropagation)              │    │
│    │     - Gradiente da saída para trás               │    │
│    │     - Atualização de pesos (Adam / SGD)          │    │
│    ├──────────────────────────────────────────────────┤    │
│    │ 4.4 Early Stopping (se perda de validação ↑)    │    │
│    └──────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Persistência (JSON)                                      │
│    → pesos + embeddings + métricas                          │
└─────────────────────────────────────────────────────────────┘
```

Interface de monitoramento (RNF-11): plot em tempo real da taxa de erro por época.

7.2 Pipeline de Inferência

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Input do usuário (texto ou voz)                          │
│    → STT se for voz                                         │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Tokenização                                              │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Injeção de contexto:                                     │
│    - Persona (tom ácido/rebelde)                            │
│    - Memória de longo prazo (JSON)                          │
│    - Estado atual da Natacha                                │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Roteamento (SLM local vs API externa)                    │
│    - baseado em tokens e tempo estimado (RF-12)             │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Forward Pass (inferência)                                │
│    → amostragem (temperature, top-k, top-p)                 │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. Detokenização                                            │
│    → texto                                                  │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 7. Saída:                                                   │
│    - TTS (áudio)                                            │
│    - Avatar + Lip Sync                                      │
│    - Log de interação (JSON)                                │
└─────────────────────────────────────────────────────────────┘
```

Latência alvo: < 2 segundos do fim do input ao início da síntese (RNF-01).

7.3 Persistência de Pesos e Embeddings

· Embeddings: JSON via nlohmann/json (um arquivo por componente).
· Pesos do Transformer: **NATC v1**, binário com `magic = 0x4E415443` (`NATC`)
  e `version = 1`, seguido de `vocab_size`, `dim`, `layers`, `max_seq` e dos
  tensores na mesma ordem do `save_pesos`.
· Configuração: um `.json` ao lado do `.bin`, com as mesmas dimensões
  (`vocab_size`, `dim`, `layers`, `max_seq`).
· Arquitetura registrada (Fase 6): `vocab=8000`, `dim=256`, `layers=4`, `max_seq=128`,
  `ff=1024`, `58.371.176` bytes.
· Config de pré-treino 16k (Fase 7): `vocab=16000` (BPE 16k), `dim=512`,
  `layers=8`, `max_seq=512`, `ff=2048`, `heads=1`, ~41,9M parâmetros. O
  formato continua em `double`, resultando em `335.059.080` bytes por checkpoint.
· Checkpoints: `--save-every N` grava a cada `N` tokens; `0`/ausente salva só
  no final. Exige `--save-pesos` e é ignorado em `--eval-only`.
· Atomicidade (main_train_eigen): arquivos temporários no mesmo diretório,
  `flush`, `close` e `rename` — primeiro o `.bin`, depois o `.json`. Uma falha no
  segundo rename remove os temporários e encerra com código `1` (RNF-07).
· Checkpoints do trainer v2: `--save-dir DIR --save-every N --keep K` grava
  `ckpt_tok<12 dígitos>.bin` (+ `.json`) e `DIR/estado.json` (época, `pos_global`,
  `gtok`, `step`, `seed`, `vocab_sha256`, `gpus`, checkpoint); a rotação mantém
  os `K` últimos `.bin` (~335 MB cada com `--keep 3`).
· Carregamento: o chat valida cabeçalho, limites de segurança, dimensões de
  cada tensor, falhas de leitura (`gcount()`) e o tamanho exato do arquivo antes
  de alocar. Não depende de config externo.

7.4 Pré-treino 16k em CUDA (trainer v2)

· Implementação: `src/treino/main_train_cuda_v2.cu`, CUDA float32 com cuBLAS e
  fallback de compilação host (smoke sem GPU). Compila com `nvcc` no Kaggle
  (`CUDA_ARCH=sm_75` para T4, `sm_60` para P100).
· Dados: loader por shards uint16 (`--pretok DIR`, `--shards-dir DIR`) lê
  `shards_manifest.json`, valida `sha256(vocab_16k.json)` contra o manifesto e
  aborta se o vocabulário mudou. Não carrega o corpus inteiro na RAM.
· Shards: 23 arquivos em `dados/pretok_16k` (2,9 GB), 1.507.557.666 tokens,
  4.139.239 linhas; `max_id=15999` (emoji 🥉), sem ids especiais vazando no
  treino. Linhas com mais de 512 tokens são fatiadas em janelas de 510 ids com
  bos/eos próprios, sem truncar.
· Config registrada: `--dim 512 --layers 8 --ff 2048 --max-seq 512 --heads 1`,
  ~41,9M parâmetros.
· Gates P2–P9 (`--gates-only`): comparam GPU ↔ Eigen antes de treinar e
  abortam em divergência. O P8 (acumulação) usa piso float32 de `1e-3`; as
  tolerâncias estritas `1e-6/1e-5/1e-5` ficam como diagnóstico. Os gates CUDA
  perturbam todos os biases `Linear` para valores não nulos (e restauram depois)
  para cobrir o uso de biases q/k/v. Antes dos gates roda o gate CPU
  `cpu_verify_grad_numerico()` (diferença central em todos os tensores,
  inclusive `lm_head`, atenção com biases, `out_proj`, GELU pré e LayerNorm),
  que independe de GPU.
· Correções de treino R1–R4 (CPU e CUDA): `d_ctx = d_res1 * Wo` antes da
  atenção; GELU backward usa o pré-GELU salvo; biases q/k/v aplicados no
  forward e acumulados em `dbq/dbk/dbv` (NATC v1 preservado); `lm_head.dW/db`
  acumulados e atualizados pelo SGD. Validação no host: gate numérico OK e
  overfit em lote fixo (8 seqs, 2L/64d/ff128/seq16, lr 3e-4, seed 42) de
  9,688 → 8,319 em 300 épocas. Gates CUDA P2–P9 devem ser reexecutados em
  ambiente com `nvcc`/GPU; os checkpoints 260M–400M foram treinados antes das
  correções.
· Avaliação: `--eval-only --pesos CKPT.bin --holdout ARQ` roda até 2 GPUs e cai
  para CPU com `--eval-cpu`; o holdout congelado é
  `dados/corpus_mix/mix_holdout.txt` (1.370 linhas, 282.350 palavras, 1,8 MB).
· Data parallel (`--gpus 2`): `--batch` é o lote global (8 no piloto, 4 por
  GPU; precisa ser divisível por 2). Cada GPU replica modelo e gradientes e o
  backward é escalado por `1/bs_global`; o all-reduce soma um pool contíguo de
  gradientes via `cudaMemcpyPeerAsync` (P2P) ou staging pinned no host,
  seguido de um único `sgd_step` por lote global. Gates P2–P9 não mudam.
· Retomada: `--retomar` lê `estado.json` (inclusive o campo `gpus`; estados
  antigos sem o campo valem como 1 GPU) e reposiciona o cursor sem decodificar
  tokens; shuffle reproduzível por `(seed, época)`. Retomada em 1 GPU é
  bit-a-bit idêntica ao treino ininterrupto; 2→1 GPU difere apenas na ordem de
  soma dos gradientes (tolerância float32, testada por
  `scripts/treino/test_dp_1v2.sh`).
· Desempenho de velocidade medido (blocos de 10M;
  `--gpus 2`, batch global 8, gates inalterados): 1 GPU ~36 min (240M→250M em
  2.128 s; 250M→260M ~36 min); 2 GPUs 260M→270M <20 min e 270M→280M 19 min;
  sessão completa 260M→400M (140.001.082 tokens) em 17.260 s (~4h47m40s;
  ~20,5 min/10M em média), sem quedas ou reinícios no log; all-reduce P2P avg
  35,8 ms (max 36,3 ms) em 47.863 passos. Ganho de velocidade ~1,8x, compatível
  com o teste isolado (1,75x–1,85x). Primeiro bloco em 2 GPUs: ~40–43 min de
  partida (compilação `nvcc`, gates P2–P9, download e carga dos pesos).
· Operação: `scripts/treino/kaggle_piloto_250m.sh` compila, roda gates, treina
  com `GPUS=1|2`, `STATE` explícito, rotação e (se `HF_REPO`/`HF_TOKEN`)
  upload em loop + varredura final; `scripts/treino/subir_marcos_hf.py` envia
  marcos de 270M–400M com ledger local idempotente. A sessão de 260M→400M
  terminou com checkpoint de 400M (`ckpt_tok000400002410.bin`) e `final.bin`;
  rotação local com 380M, 390M e 400M. Cota do Kaggle: 30h/semana.
· Qualidade: loss de treino por lote registrada (bloco 270M–280M com média
  ~6,656, faixa 6,621–6,673; 260M–270M ~6,601; 400M 6,656), sem melhora
  sustentada; holdout congelado medido em 30/12/2026 com `--eval-only` em
  2 GPUs T4 (1.370 seqs, 517.757 tokens): loss/token 7,13472 (260M), 7,06134
  (270M), 7,01155 (280M), 6,84047 (400M); ppl 1254,79, 1166, 1109,37, 934,927
  (melhora monotônica, −25,5% de perplexidade). As perdas absolutas seguem
  altas e a geração continua incoerente; no marco de 400M, os três prompts
  fixos (50 tokens) repetem o prompt e misturam fragmentos de português
  (inclusive jurídico) com tokens Unicode raros/estrangeiros e pontuação
  quebrada; não há conclusão de qualidade de diálogo.
· Referência detalhada: `docs/arquitetura/pretreino_16k_shards.md`; log bruto da
  sessão em `log360_400.txt` (não versionado).

7.5 Chat de Terminal e Inferência

· Implementação: `chat_cli.cpp` em C++17, compilado por `g++` ou pelo alvo CMake
  `natacha_chat`.
· Pesos: leitura direta do binário NATC v1; o antigo `output_pesos.json.json`
  não é mais necessário.
· Tokenização: padrão BPE v2 (`dados/embeddings/holdout/fase6/bpe_v2/vocab.json`,
  8000 tokens), com `<unk>`, `<s>`, `</s>`, `<pad>` e marcador `▁` como sufixo
  de fim de palavra. O loader também aceita a convenção BPE 16k
  (`<|unk|>=0`, `<|bos|>=1`, `<|eos|>=2`, `<|pad|>=3`, `<|user|>=4`,
  `<|assistant|>=5`) quando `--vocab` aponta para
  `dados/embeddings/bpe_16k/vocab_16k.json`. Codificação por ordem de merges
  inferida dos IDs; decodificação remove os tokens especiais.
· Prompt: `<s>` + histórico + entrada atual; contexto truncado para
  `max_seq - max_tokens` e defesa adicional no loop de geração.
· Geração: amostragem por temperatura e top-k, com `max_tokens=40`,
  `temperatura=0.8`, `top_k=40` e `seed=42` por padrão; `top_k=0` desliga o corte.
· Entrada: limite de 2048 caracteres por linha, histórico de até 4096 tokens,
  sanitização de caracteres de controle, EOF e `Ctrl+C` tratados.
· Banner ASCII respeita `NO_COLOR` e `isatty`.

O treino do Transformer é sequencial (1 thread). O benchmark térmico registrou
**83,0 °C** no `Package id 0`, próximo do limite `high = 85,0 °C` da máquina;
por isso o paralelismo multi-thread em CPU foi adiado nesta etapa.

---

8. ARQUITETURA DE INTEGRAÇÃO

8.1 Ferramentas Externas

Todas as ferramentas externas são ferramentas operáveis, não dependências rígidas (RN-11):

Ferramenta Linguagem Protocolo Função
ARCA TypeScript (Angular) REST + Event Bus Comparação de preços
Sentinel Rust Event Bus Segurança, logs imutáveis
EditeCC TypeScript (Next.js) Event Bus Formatação ABNT
Analytics (a definir) REST Análise de dados
OpenCode (a definir) REST Desenvolvimento

8.2 Formato de Mensagem do Event Bus

Mensagens cross-language usam JSON como formato neutro:

```json
{
  "header": "ARCA_PRICE_UPDATE",
  "source": "arca",
  "target": "natacha",
  "priority": "P2",
  "timestamp": "2026-09-15T17:36:00Z",
  "payload": {
    "product": "arroz",
    "price": 24.90,
    "location": "São Vicente",
    "variation": -0.10
  }
}
```

8.3 Seleção Dinâmica de Ferramentas

A Natacha não segue roteamento fixo (RF-11.1). Ela avalia caso a caso:

· Tarefa de formatação → EditeCC
· Tarefa de segurança → Sentinel
· Tarefa de preços → ARCA
· Tarefa de análise → Analytics
· Tarefa de código → OpenCode

Se uma ferramenta está indisponível, ela tenta rota alternativa (SLM local) ou informa com a persona ativa.

---

9. SEGURANÇA

9.1 Regra de Ouro

Nunca acesso direto ao banco de dados. Toda operação passa por funções controladas.

9.2 Funções Controladas

Exemplos de assinaturas permitidas (nomes ilustrativos — a implementação real é privada):

```cpp
// PERMITIDO
Produto buscar_produto(const std::string& nome);
std::vector<Comparacao> comparar_precos(ProdutoId id);
Lista criar_lista(UsuarioId uid, const std::vector<Item>& itens);
void registrar_log(const LogEntry& entry);  // append-only, SHA-256

// PROIBIDO
ResultSet executar_sql_qualquer_coisa(const std::string& sql);
```

9.3 Logs Imutáveis (RNF-06)

· Formato: texto estruturado (JSON Lines).
· Imutabilidade: append-only + hash SHA-256 encadeado.
· Local: Porão DISCO.
· Proteção: arquivo com permissão restrita, validação por hash a cada leitura.

9.4 Camadas de Defesa

Camada Mecanismo
1 Mediação via funções controladas (RN-04)
2 Perfis de escopo por projeto (RF-16)
3 Veto autônomo (RN-10)
4 Análise preditiva de impacto (RN-09)
5 Validação humana em ações de alto risco (RF-18)
6 Logs imutáveis com hash (RNF-06)
7 Isolamento de threads (RNF-10)
8 Sentinel (Rust) — detecção de ataques

---

10. ESTRUTURA DE DIRETÓRIOS

```
NATACHA/
├── src/                      ← CÓDIGO (versionado)
│   ├── core/                 ← neurônio, MLP
│   ├── embeddings/           ← Skip-gram, EmbeddingManager, tokenizer, BPE, main_train_eigen
│   ├── rnn/                  ← LSTMCell, RNNLayer, OutputLayer
│   ├── attention/            ← Fase 5/6: Attention, MHA, LayerNorm, FeedForward, TransformerBlock
│   ├── attention_eigen/      ← atenção 2D em Eigen (chat e trainer)
│   ├── treino/               ← trainer v2 CUDA (main_train_cuda_v2.cu)
│   ├── agent/                ← Modo Agente (especificado)
│   └── vision/               ← experimentos de visão
├── include/natacha/          ← headers públicos
├── scripts/                  ← CÓDIGO (versionado)
│   ├── normalizacao/         ← limpar_corpus.py, colocar_acentos.py
│   ├── treino/               ← pretokenizar.py, Kaggle, marcos HF, DP test
│   ├── exportacao/
│   ├── manutencao/
│   ├── dados/                ← extração (Wikipédia, GigaVerbo, Carolina, Madras1)
│   ├── inspecao/
│   └── limpeza/
├── dados/
│   ├── pesos/                ← pesos treinados (.json)
│   ├── corpus_mix/           ← mix_treino.txt (fora do git) + mix_holdout.txt
│   ├── pretok_16k/           ← 23 shards uint16 + manifesto (fora do git, 2,9 GB)
│   └── embeddings/
│       ├── original/         ← fonte da verdade (autorais versionados)
│       ├── limpo/            ← derivado — fora do git
│       ├── acentuado/        ← derivado — fora do git
│       ├── bpe_16k/          ← vocab BPE 16k versionado
│       ├── holdout/fase6/    ← BPE v2 e holdout da Fase 6
│       ├── relatorios/       ← auditoria pequena — versionada
│       └── *.json / *.bin    ← embeddings e pesos — fora do git
├── docs/                     ← DOCUMENTAÇÃO (versionada)
│   ├── visao/                ← personalidade, casa, Félix, roadmap
│   ├── requisitos/           ← requisitos e licenças de dados
│   ├── arquitetura/          ← este documento e planos técnicos
│   ├── assets/               ← banners, logos, figurinhas
│   ├── STATUS.md             ← estado real por fase
│   ├── REFERENCIAS.md
│   ├── DIAGRAMAS.md
│   └── LEIGOS.md
├── pessoal/                  ← RECORDAÇÃO PESSOAL — fora do git
│   └── galeria/              ← imagens afetivas da Casa
├── historico/                ← versões antigas (histórico local)
├── tests/                    ← testes unitários
├── build/                    ← gerado pelo CMake (fora do git)
├── chat_cli.cpp              ← chat de terminal — NATC v1 + BPE v2 (alvo natacha_chat)
├── CMakeLists.txt
└── README.md
```

**Regra dos três níveis:** `src/`, `scripts/` e `docs/` são versionados. Dados
derivados (`limpo/`, `acentuado/`), arquivos grandes (`*.json`, `*.bin`) e a
recordação pessoal (`pessoal/`) ficam fora do git. Detalhes em
`dados/embeddings/README.md`.

---

11. ESTRATÉGIA DE TESTES

11.1 Níveis

Nível Escopo Framework
Unitário Funções e classes individuais Google Test
Integração Módulos + Event Bus Google Test + mocks
Sistema Chat + Agente simultâneos Testes end-to-end

11.2 Cobertura Alvo (RNF-08)

· Módulos neurais: ≥ 80%
· Event Bus: ≥ 80%
· Módulos de persistência: ≥ 80%
· Interface: ≥ 60% (mais difícil de testar unitariamente)

11.3 Testes Críticos (obrigatórios)

· Convergência do Perceptron OR em ≤ 1000 épocas (RNF-03)
· MLP resolve XOR com erro < 0.01
· Skip-gram gera embeddings semanticamente coerentes
· Latência do Event Bus < 10 ms (RNF-02)
· Interrupção P0 do Felix em < 100 ms
· Recusa autônoma aciona em 3 cenários-teste (RF-18.2)

---

12. ROADMAP TÉCNICO

Fase Entregável Documentos Status
0 Fundamentos matemáticos — Concluída
1 Perceptron + OR RF-29 Concluída
2 MLP + XOR + Embeddings RF-30, RF-31 Concluída
3 Skip-gram + JSON (corpus v39) RF-31.1 Concluída
4 RNN + LSTM (forward + BPTT) RF-32 Concluída
5 Self-Attention RF-33 Concluída
6 Transformer RF-34 Concluída (pipeline); geração incoerente
7 SLM (10M–50M params) RF-35, RF-36 Em andamento — pré-treino 16k (~41,9M) rodou de 260M a 400M em CUDA/Kaggle (checkpoint 400M gerado); holdout medido (ppl 1254,79 → 934,927), geração ainda incoerente
7.5 MoE Hierárquica 8x8 + Expert de Identidade — Visão de longo prazo
8 Escala + CUDA — CUDA/2 GPUs em uso antecipado no pré-treino 16k; escala maior/MoE futura
9 Sótão Quântico (Qiskit) RF-38.x Futura (desejável)
10 LLM Completa — Visão de longo prazo

Meta paralela: o holdout de 260M/270M/280M/400M já foi medido com `--eval-only` (melhora monotônica, mas perdas absolutas altas) e a geração do checkpoint de 400M foi exercitada (incoerente); nenhuma conclusão de qualidade de diálogo deve ser tirada antes de a geração melhorar. A loss de treino do bloco 270M–280M está registrada (média ~6,656). O paralelismo multi-thread em CPU segue adiado (83,0 °C no `Package id 0`, limite `high = 85,0 °C`); o treino pesado usa CUDA/GPU com data parallel de 1 ou 2 GPUs.

---

13. 
## N. CONEXÕES

### Documentos internos do projeto
- `REQUISITOS.md` v3.2 — RN-XX, RF-XX
- `ROADMAP.md` v3.4 — fases, marcos e calendário
- `GLOSSARIO.md` v2.3 — termos técnicos
- `CASA.md` v2.1 — Fase D
- `FELIX.md` v2.2 — Fase C + Fase Reservada
- `QUANTUM_THEORY.md` v2.1 — Fase 9
- `INTEGRACOES.md` v3.1 — Fase E
- `PERSONALIDADE.md` v3.1 — Fase A
- `FASE4.md` v2.1 — detalhamento da Fase 4

### Referências externas
> Bibliografia completa em `REFERENCIAS.md`.
> Este documento cita: [1], [2], [3], [8], [9].

---

"De neurônio a Transformer, tijolo por tijolo."

— Documento de Arquitetura, Projeto Natacha — Arquitetura de Alma.

---
