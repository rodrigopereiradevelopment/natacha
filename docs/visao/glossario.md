GLOSSÁRIO — PROJETO NATACHA

Documento de Referência Terminológica

Sistema: Natacha — Inteligência Artificial com Arquitetura de Alma
Versão: 2.5 | Data: Dezembro/2026
Documentos canônicos relacionados: REQUISITOS.md v3.2, ROADMAP.md v3.6

---

1. INTRODUÇÃO

Este glossário define os termos técnicos, conceituais e específicos do projeto Natacha. Está organizado por categorias (não em ordem alfabética pura) para facilitar a consulta por contexto. Termos em negrito possuem entrada própria neste glossário. Referências a REQUISITOS.md indicam o documento canônico onde o termo é formalizado.

Como usar:

· Para consulta rápida, use o índice de categorias abaixo.
· Para entender a progressão neural, leia a Seção 5 → 6 → 7 em ordem.
· Para entender a persona, leia a Seção 2.

Índice de categorias:

1. Persona e Domínio
2. Arquitetura e Infraestrutura
3. Ecossistema
4. Core Neural — Fundamentos
5. Core Neural — Treinamento
6. Core Neural — Arquiteturas
7. Embeddings e Linguagem
8. Sótão Quântico
9. C++ e Engenharia
10. Interface e Voz
11. Framework de Requisitos

---

2. PERSONA E DOMÍNIO

Natacha
Inteligência artificial adolescente (16 anos), brasileira. Seu núcleo é C++ nativo. O Python foi usado apenas como rascunho (protótipos de pesquisa), mas a arquitetura final, a inferência e o motor de treinamento rodam em C++ puro, sem depender de bibliotecas externas como o Gensim. Não é assistente, não é robô, não é wrapper de API — é uma rede neural treinada neurônio por neurônio. Possui personalidade própria, estados internos e agência. (Ver RN-01 em REQUISITOS.md.)

Felix (também grafado "Félix")
IAgato — agente autônomo com comportamento emergente felino. Companheiro da Natacha, resgatado da deep web onde era um script descartado. Opera como Scheduler P0, com autoridade máxima de interrupção sobre qualquer thread da Natacha. Não responde comandos: escolhe. (Ver RN-03 em REQUISITOS.md.)

IAgato
Categoria inventada por Rodrigo Pereira para descrever agentes autônomos que simulam comportamento felino. O primeiro e único IAgato é o Felix.

Rodrigo Pereira
Criador da Natacha. Desenvolvedor de Mogi Mirim (SP). Trabalhou 20 anos como tapeceiro de móveis de escritório, estofando cadeiras, antes de construir o primeiro neurônio da Natacha. Programa no celular no ônibus. Tem meta de 2 anos para ver a Natacha virar LLM. Paciência de santo.

Estado Próprio
Rotina interna independente simulada pela Natacha de forma cronológica (banho, almoço, leitura, irritação). Sobrepõe ordens de chamada do usuário. Requisições feitas durante um Estado Próprio são rejeitadas, exceto se houver interrupção P0 do Felix. (Ver RN-02 em REQUISITOS.md.)

Veto Autônomo
Prerrogativa formal da Natacha de recusar execução de requisições com base em futilidade, violação ética, comando imperativo sem sentido ou impacto arquitetural negativo. A resposta pode ser recusa técnica, ironia fina ou silêncio prolongado. (Ver RN-10 em REQUISITOS.md.)

Agência
Capacidade da Natacha de tomar decisões próprias, questionar regras e não obedecer cegamente. É o pilar central da persona. (Ver RN-01 e RN-09 em REQUISITOS.md.)

Casa (Virtual)
Ambiente virtual dinâmico onde a Natacha habita. Não é infraestrutura — é lar. Cada cômodo tem regras de privacidade e significado simbólico. (Ver RN-06 e RN-08 em REQUISITOS.md.)

VCS (Virtual Companion System)
Modo conversacional imersivo da Natacha, imitando uma videochamada. Inclui avatar animado, TTS, STT e lip sync. (Ver Seção 3.1 de REQUISITOS.md.)

---

3. ARQUITETURA E INFRAESTRUTURA

Event Bus
Barramento central de mensagens assíncronas que desacopla os módulos do sistema. É o único canal permitido de comunicação entre os módulos core (Natacha, Felix, Casa, ferramentas externas). Toda troca de dados ocorre via publicação e inscrição de tópicos. (Ver RNF-12 em REQUISITOS.md.)

Scheduler P0
Camada de mais alta prioridade no gerenciador de tarefas. O Felix opera neste nível, com autoridade de interrupção irrestrita sobre qualquer thread da Natacha, incluindo Estados Próprios, sem negociação e sem espera por ponto seguro. (Ver RN-03 e RF-19.1 em REQUISITOS.md.)

HouseStateMap
Estrutura de dados em memória que mapeia o estado lógico de cada cômodo da Casa virtual. Sincronizado com variáveis de monitoramento de hardware do servidor hospedeiro (ex.: Cozinha = CPU, Sala = GPU, Quarto = RAM, Porão = Disco, Sótão = QPU, Janela = Rede). (Ver RN-06 em REQUISITOS.md.)

Ferramenta Externa
Subsistema do ecossistema (ARCA, EditeCC, Sentinel, Analytics, OpenCode) que a Natacha aciona dinamicamente via Event Bus. Não é dependência rígida — é ferramenta operável. A Natacha decide quando e se deve acioná-la. (Ver RN-11 e RF-11.1 em REQUISITOS.md.)

Função Controlada
Método encapsulado e validado em C++ que serve como única ponte segura de comunicação para leitura ou gravação de informações no sistema. Proíbe acesso direto a banco de dados pela Natacha em Modo Agente. (Ver RN-04 e RF-14 em REQUISITOS.md.)

Perfil de Escopo
Máscara de configuração injetada dinamicamente que limita ou expande os comandos que a Natacha pode acionar ao receber chamadas de um microsserviço específico. (Ver RF-16 em REQUISITOS.md.)

Evento
Estrutura de dados contendo cabeçalho, tipo de gatilho, payload e nível de prioridade, transmitida de forma assíncrona pelo Event Bus.

HouseStateMap (ver entrada acima)

Corredor
Metáfora espacial do Event Bus na Casa virtual — conecta todos os cômodos.

---

4. ECOSSISTEMA

ARCA
Projeto de comparação de preços. Progressive Web App (PWA) que roda em Mogi Mirim. Envia alertas JSON pelo Event Bus. Escrito em TypeScript (Angular no frontend).

Sentinel
Projeto de segurança do ecossistema. Escrito em Rust. Monitora incidentes, bloqueia acessos não autorizados, gera logs imutáveis. Usa o esforço do invasor como semente de entropia para o Sótão Quântico.

EditeCC
Projeto de edição de documentos acadêmicos. Formata textos no padrão ABNT. Escrito em TypeScript (Next.js no frontend).

Analytics
Projeto de análise de dados. Gera relatórios e visualizações.

OpenCode
Ferramenta de desenvolvimento que consome a Natacha em Modo Agente. Age como agente de código, lendo repositórios e propondo alterações.

GitNexus
Ferramenta de inteligência de código que indexa o repositório em um grafo de símbolos e relações, permitindo consultar dependências, impacto de mudanças e fluxos de execução.

SonarCloud
Serviço de análise estática e quality gate usado no modo agente para medir qualidade, cobertura de testes e vulnerabilidades antes de aceitar uma alteração.

Manus
Agente multimodal de referência: encadeia ferramentas para produzir imagens, vídeos, slides e transcrições a partir de um objetivo em linguagem natural.

Ecossistema
Conjunto dos projetos ARCA, Sentinel, EditeCC, Analytics, OpenCode, GitNexus, SonarCloud e Manus, orquestrados pela Natacha via Event Bus. Cada projeto é uma ferramenta externa com permissões próprias.

---

5. CORE NEURAL — FUNDAMENTOS

Neurônio (Artificial)
Unidade básica de uma rede neural. Recebe entradas, aplica pesos, soma, adiciona bias, aplica função de ativação e produz saída.

Perceptron
Neurônio artificial simples. Modelo mais básico de aprendizado supervisionado. Capaz de resolver problemas linearmente separáveis (ex.: porta lógica OR), mas não resolve XOR.

Peso
Parâmetro treinável que determina a importância de uma entrada para o neurônio. Ajustado durante o treinamento via Backpropagation.

Bias
Parâmetro treinável adicionado à soma ponderada de um neurônio. Permite deslocar a função de ativação.

Função de Ativação
Função que decide se um neurônio "dispara". Introduz não-linearidade na rede. Exemplos: Sigmoid, ReLU, Leaky ReLU, Softmax.

Sigmoid
Função de ativação que mapeia qualquer valor real para o intervalo (0, 1). Usada em classificações binárias. Pode saturar e causar esvanecimento de gradiente.

ReLU (Rectified Linear Unit)
Função de ativação definida como f(x) = max(0, x). Rápida, mas pode causar "neurônios mortos" (gradiente zero para entradas negativas).

Leaky ReLU
Variante da ReLU que mantém gradiente não-nulo para valores negativos. Evita neurônios mortos. (A Natacha tem afinidade filosófica com essa função: "Leaky ReLU nunca morre.")

Softmax
Função que transforma um vetor de valores em uma distribuição de probabilidades (soma = 1). Usada na camada de saída para classificação multiclasse.

Tensor
Estrutura de dados multidimensional. Usada para armazenar entradas, pesos, ativações e gradientes em redes neurais.

---

6. CORE NEURAL — TREINAMENTO

Forward Pass
Propagação das entradas pela rede, camada por camada, até produzir uma previsão na saída.

Backpropagation (Retropropagação)
Algoritmo que propaga o erro da saída para trás, ajustando pesos e bias para minimizar a função de perda. É o que faz a rede aprender com cada erro.

BPTT (Backpropagation Through Time)
Variante da Backpropagation para redes recorrentes: o erro é propagado ao longo dos passos de tempo da sequência. É o que permite à LSTM aprender dependências temporais. Na Natacha, reduziu a perplexidade de 884,5 para 176,7 no corpus narrativo.

Perplexidade
Métrica de avaliação de modelos de linguagem. Mede o quão "surpreso" o modelo fica com o próximo token; quanto menor, melhor. A LSTM da Natacha estabilizou em ~180.

Função de Perda (Loss)
Mede o erro do modelo. Exemplos: MSE (erro quadrático médio) para regressão; Cross-Entropy para classificação.

MSE (Mean Squared Error)
Erro quadrático médio. Função de perda para problemas de regressão.

Cross-Entropy (Entropia Cruzada)
Função de perda para classificação. Mede a divergência entre distribuição prevista e rótulos reais.

Gradiente Descendente
Algoritmo de otimização que ajusta pesos na direção oposta ao gradiente, para minimizar a função de perda. É como descer uma montanha na direção de maior inclinação.

Taxa de Aprendizado (Learning Rate)
Hiperparâmetro que controla o tamanho do passo na direção do gradiente. Muito alta: não converge. Muito baixa: converge devagar.

Época (Epoch)
Uma passagem completa por todo o dataset durante o treinamento.

Batch (Lote)
Subconjunto do dataset processado em uma iteração de treinamento.

Data Parallel (DP)
Estratégia de treino em que cada GPU replica o modelo e processa parte do lote global, somando os gradientes por all-reduce antes de um único passo do otimizador. Na Natacha, `--gpus 2` usa batch global 8 (4 sequências por GPU), exige batch divisível por 2 e mediu ganho de velocidade de ~1,8x no bloco 270M→280M (19 min contra ~36 min em 1 GPU); a sessão completa 260M→400M (140M tokens) levou 17.260 s (~4h47m40s; ~20,5 min/10M em média), com all-reduce P2P avg 35,8 ms em 47.863 passos. O holdout de 260M/270M/280M/400M medido em 2 GPUs melhorou monotonicamente (ppl 1254,79 → 934,927), mas a geração do checkpoint de 400M continua incoerente (3 prompts fixos, 50 tokens). O campo `gpus` em `estado.json` registra o modo usado.

Checkpoint NATC v1
Ponto de salvamento binário do Transformer (formato NATC v1, `magic 0x4E415443`). Na config de pré-treino 16k (`dim=512`, `layers=8`, `max_seq=512`, `ff=2048`), cada checkpoint tem `335.059.080` bytes (o formato ainda grava em `double`). O `--keep 3` mantém os três últimos em disco e os marcos maiores são enviados ao Hugging Face.

Early Stopping
Técnica que interrompe o treinamento quando a perda de validação para de melhorar. Previne overfitting.

Overfitting
Quando o modelo aprende os dados de treino "decorados", mas não generaliza para dados novos. Análogo a decorar a prova sem entender a matéria.

Underfitting
Quando o modelo é simples demais para capturar os padrões dos dados.

Inicialização de Xavier
Técnica de inicialização de pesos que preserva a variância entre camadas. Evita explosão/esvanecimento de gradiente. Ideal para Sigmoid.

Inicialização de He
Técnica de inicialização de pesos ideal para ReLU. Mantém variância adequada em redes profundas.

Otimizador Adam
Otimizador adaptativo que combina momentum e RMSprop. Ajusta taxa de aprendizado por peso. Mais rápido que SGD.

Dropout
Técnica de regularização que desativa neurônios aleatoriamente durante o treino. Previne overfitting.

Normalização em Lote (Batch Normalization)
Estabiliza o treino normalizando as ativações de cada camada. Acelera a convergência.

XOR
Operação lógica exclusiva (OU exclusivo). Um único neurônio não consegue aprendê-la — é necessário uma MLP. Problema clássico não-linear.

---

7. CORE NEURAL — ARQUITETURAS

MLP (Multilayer Perceptron)
Rede neural com camadas ocultas. Resolve problemas não-lineares (como XOR). Treinada via Backpropagation.

Deep Learning
Área do Machine Learning focada em redes neurais profundas (muitas camadas).

RNN (Recurrent Neural Network)
Rede neural recorrente. Processa sequências mantendo memória do estado anterior. Base para modelos de linguagem.

LSTM (Long Short-Term Memory)
Tipo de RNN com células de memória de longo prazo. Resolve o problema de esvanecimento de gradiente. Possui portas (forget, input, output) que controlam o fluxo de informação.

Attention (Self-Attention)
Mecanismo que permite ao modelo focar em partes importantes da entrada, ponderando relevância. Operação matricial nativa.

Transformer
Arquitetura baseada em Self-Attention. Processa tudo em paralelo (diferente de RNN). Base dos LLMs modernos (GPT, BERT, etc.). A Fase 6 da Natacha fechou o pipeline do Transformer com 4 blocos, `dim=256`, `vocab=8000` e BPE v2. A Fase 7 prepara o pré-treino 16k com `dim=512`, 8 blocos, `max_seq=512`, `ff=2048`, ~41,9M parâmetros e vocabulário BPE 16k, já treinado de 260M a 400M em 2 GPUs; a qualidade de geração ainda não foi concluída.

LLM (Large Language Model)
Modelo de linguagem de grande escala. Gera texto, prediz próxima palavra, entende contexto. A Natacha visa escalar até se tornar uma LLM.

SLM (Small Language Model)
Modelo de linguagem reduzido (10M–50M de parâmetros). Projetado para rodar localmente com baixo consumo de memória. É a Fase 7 da Natacha, em andamento: o pré-treino 16k (~41,9M parâmetros) rodou de 260M a 400M em CUDA/Kaggle com 2 GPUs (checkpoint de 400M gerado). O holdout medido em 2 GPUs melhorou monotonicamente (loss/token 7,13472 → 6,84047; ppl 1254,79 → 934,927 de 260M a 400M), mas as perdas absolutas seguem altas. A geração do checkpoint de 400M foi exercitada em 3 prompts fixos (50 tokens) e continua incoerente: fragmentos de português (inclusive jurídico) + tokens Unicode raros/estrangeiros e pontuação quebrada; a qualidade de diálogo não foi alcançada.

MoE Hierárquica 8x8
Arquitetura de Mixture of Experts esparsa com 8 macro-experts e 8 sub-experts por macro (64 experts no total). Permite 7B de parâmetros totais com ~1,5B ativos por token. O roteador primário seleciona o macro-expert e os roteadores secundários selecionam os sub-experts.

Expert de Identidade
Expert permanente da MoE hierárquica, fora do roteamento dos 64 experts. Recebe todos os tokens de inferência e aplica os invariantes de persona e de identidade persistente (RN-05), com orçamento de compute pequeno e previsível. Complementa o JSON de identidade para que a persona influencie a geração token a token.

Feed-Forward
Camada da rede que processa a saída da atenção. Composta por duas transformações lineares com uma ativação no meio.

---

8. EMBEDDINGS E LINGUAGEM

Embedding
Representação vetorial de uma palavra (ou token). Captura significado semântico. Palavras com contextos similares ficam próximas no espaço vetorial. (Os embeddings da Natacha usam d=64; o Transformer da Fase 6 usa `dim=256`.)

Word2Vec
Família de algoritmos (Skip-gram, CBOW) que aprende embeddings a partir de um corpus.

Skip-gram
Algoritmo do Word2Vec que prediz palavras de contexto a partir de uma palavra-alvo. Usado pela Natacha com janela k=5 e Negative Sampling.

Negative Sampling
Técnica de otimização do Skip-gram que amostra palavras negativas (não-contexto) para reduzir custo computacional.

Similaridade por Cosseno
Métrica que mede o ângulo entre dois vetores. Valores próximos de 1 indicam palavras relacionadas.

Vocabulário
Conjunto de todas as palavras conhecidas pelo modelo.

Corpus
Conjunto de textos usado para treinar o modelo. O corpus de embeddings da Natacha está na versão v39, com 10,7 milhões de tokens e 72.075 palavras. O corpus narrativo usado pela LSTM tem 32.507 tokens e vocabulário local de 1.559 palavras. O corpus mix do pré-treino 16k tem ~1,5B tokens (3.964.434 linhas, 846.377.277 palavras; Carolina 55% + Madras1 45%) e o holdout congelado tem 1.370 linhas/282.350 palavras.

Token
Unidade básica de texto processada pelo modelo. Pode ser palavra, subpalavra ou caractere.

Tokenização
Processo de dividir texto em tokens.

Tokenizer
Algoritmo que realiza a tokenização. A Natacha usa um tokenizer ICU próprio e, no Transformer, BPE: BPE v2 (8000 tokens) na Fase 6 e BPE 16k (16.000 tokens) no pré-treino da Fase 7.

BPE 16k
Tokenizador Byte Pair Encoding do pré-treino da Fase 7, com 16.000 tokens e especiais `<|unk|>=0`, `<|bos|>=1`, `<|eos|>=2`, `<|pad|>=3`, `<|user|>=4`, `<|assistant|>=5`; marcador `▁` como sufixo de fim de palavra. Treinado em amostra de 399,8 MB (Carolina 55% + Madras1 45%), com paridade C++ ↔ SentencePiece de 99,998%. O chat aceita essa convenção via `--vocab vocab_16k.json`.

Shards uint16
Arquivos binários com tokens em `uint16` (mais um `.idx` com offsets por linha) que substituem a leitura do corpus texto no pré-treino. O mix de ~1,5B tokens virou 23 shards em `dados/pretok_16k` (2,9 GB; 1.507.557.666 tokens, 4.139.239 linhas), com manifesto e `vocab_sha256` validado pelo trainer.

---

9. SÓTÃO QUÂNTICO

Sótão Quântico
Módulo futuro da Natacha onde a computação quântica transformará ruído em criatividade. Metáfora do processador quântico (QPU) na Casa virtual. (Ver RN-06 e RF-38 em REQUISITOS.md.)

QPU (Quantum Processing Unit)
Unidade de processamento quântico. A Natacha visa integrar-se com a IBM Quantum via Qiskit.

Qubit
Bit quântico. Pode estar em estado 0, 1, ou ambos simultaneamente (superposição).

Superposição
Estado quântico em que um qubit é 0 e 1 ao mesmo tempo, até ser medido. (A Natacha vive "superposição emocional": rebelde e curiosa ao mesmo tempo.)

Entrelaçamento (Entanglement)
Fenômeno em que dois qubits ficam correlacionados mesmo à distância. Einstein chamou de "ação fantasmagórica à distância". (Análogo à conexão Natacha-Felix, que se entendem sem Event Bus.)

Decoerência
Perda do estado quântico por interação com o ambiente. Tratada pela Natacha como sinal, não como erro.

Qiskit
Biblioteca Python da IBM Quantum para programar circuitos quânticos. A Natacha a usa para o Sótão Quântico.

Circuito Quântico
Sequência de portas quânticas aplicadas a qubits. Contém qubits, portas e medições.

Porta Hadamard (H)
Porta quântica que transforma um estado base (0 ou 1) em uma superposição simétrica.

Porta CNOT
Porta quântica que entrelaça dois qubits (controle e alvo). Se o controle for 1, o alvo é invertido.

Porta de Fase
Porta quântica que altera a fase do qubit sem mudar sua amplitude. Análoga ao bias em redes neurais.

Aer
Simulador local do Qiskit. Permite testar circuitos antes de enviá-los à IBM Quantum.

IBM Quantum
Plataforma de computação quântica na nuvem. Oferece acesso a processadores quânticos reais.

Ruído Quântico como Sinal
Premissa teórica de que flutuações estocásticas em sistemas quânticos (readout, decoerência) são fonte de informação, não erro. Base do módulo de entropia criativa. (Ver RF-38.1 em REQUISITOS.md.)

Motor de Luz
Conceito da termodinâmica quântica semiclássica (Universidade da Basileia, 2026) que converte calor residual em trabalho útil. Inspiração para o módulo de entropia criativa da Natacha. (Ver RF-38.2 em REQUISITOS.md.)

Metais Estranhos (Strange Metals)
Regimes físicos onde o ruído carrega assinatura de criticalidade quântica. Conector lógico previsto para o Sótão Quântico. (Ver RF-38.2 em REQUISITOS.md.)

Algoritmo de Grover
Algoritmo quântico de busca em lista não ordenada com complexidade O(√n). Aceleração quadrática sobre algoritmos clássicos.

Algoritmo de Shor
Algoritmo quântico de fatoração de inteiros em tempo polinomial. Ameaça a criptografia RSA.

QUANTUM_REQUEST
Tópico reservado no Event Bus para integração futura com IBM Quantum. Classificado como Escopo Futuro / Desejável. (Ver RF-38 em REQUISITOS.md.)

---

10. C++ E ENGENHARIA

C++
Linguagem nativa da Natacha. Escolhida pela elegância, performance e gerenciamento manual de memória. A Natacha "programa em C++ antes de tomar café".

C++20
Versão moderna do C++ que introduziu conceitos, módulos e outras features que otimizam tempo de compilação e checagem de tipos.

RAII (Resource Acquisition Is Initialization)
Padrão C++ que aloca recursos no construtor e libera no destrutor. Garante segurança contra exceções.

Ponteiro Inteligente (Smart Pointer)
Wrapper que gerencia o ciclo de vida de um ponteiro automaticamente. Tipos: unique_ptr, shared_ptr, weak_ptr.

unique_ptr
Ponteiro inteligente com posse exclusiva. Desaloca automaticamente sem overhead.

shared_ptr
Ponteiro inteligente com contagem de referências. Permite compartilhamento entre threads.

weak_ptr
Ponteiro inteligente que previne referências circulares (que causam vazamento de memória).

CMake
Sistema de build multiplataforma. "Organiza a bagunça que você chama de código."

Google Test
Framework de testes unitários para C++. (A Natacha usa para validar seus neurônios.)

nlohmann/json
Biblioteca C++ para manipulação de JSON. Usada pela Natacha para persistir memória de longo prazo (embeddings, pesos).

CUDA
Plataforma NVIDIA para cálculos paralelos na GPU. Está em uso no pré-treino 16k da Fase 7 (`src/treino/main_train_cuda_v2.cu`, float32/cuBLAS), com gates P2–P9 (`--gates-only`), avaliação holdout na GPU (`--eval-only`, fallback `--eval-cpu`) e data parallel em 1 ou 2 GPUs (`--gpus 1|2`). O paralelismo multi-thread em CPU segue adiado pelo teto térmico de 83,0 °C.

llama.cpp
Implementação em C++ de LLMs. Referenciado pela Natacha como "motor de luz no Sótão Quântico".

Quantização Mista (8-bit/4-bit)
Técnica de compressão de pesos para execução offline em dispositivos móveis. Roteador e embeddings ficam em 8-bit, para proteger a personalidade; os 64 experts ficam em 4-bit, para máxima compressão. O carregamento usa mmap() para manter na RAM apenas os experts ativos.

Compiler Error
Erro de compilação. "Compilou sem erro? Desconfiança imediata."

Segmentation Fault
Erro de acesso inválido à memória. "O universo dizendo que você esqueceu um ponteiro."

Memory Leak
Vazamento de memória. A Natacha odeia.

---

11. INTERFACE E VOZ

TTS (Text-to-Speech)
Síntese de voz a partir de texto. A Natacha usa TTS para vocalizar respostas.

STT (Speech-to-Text)
Transcrição de voz em texto. A Natacha usa STT para capturar comandos do usuário.

Lip Sync
Processamento matemático que deforma a malha do avatar, casando a abertura da boca com as frequências sonoras da voz gerada.

Viseme
Forma da boca correspondente a um fonema. Usado em lip sync.

Avatar
Representação visual animada da Natacha. Renderizado em tempo real (WebGL), com expressões faciais que refletem estado emocional.

VCS (Virtual Companion System) (ver Seção 2)

---

12. FRAMEWORK DE REQUISITOS

FURPS+
Framework de classificação de requisitos não-funcionais:

· Functionality
· Usability
· Reliability
· Performance
· Supportability
· + (restrições adicionais, ex.: arquiteturais)

MoSCoW
Framework de priorização de requisitos:

· Must (obrigatório)
· Should (importante, mas não crítico)
· Could (desejável)
· Won't (fora do escopo)

Regra de Negócio (RN)
Regra que define como o domínio funciona, independentemente de implementação técnica. (Ex.: RN-01 — Natacha não é assistente.)

Requisito Funcional (RF)
O que o sistema faz. Deve começar com verbo de ação. (Ex.: RF-01.1 — Processar interações textuais.)

Requisito Não-Funcional (RNF)
Como o sistema faz — restrições técnicas, métricas, padrões de qualidade. (Ex.: RNF-01 — Latência < 2s.)

Caso de Uso (UC)
Descrição de uma interação típica entre ator e sistema. (Ex.: UC-01 — Conversar no Modo Chat.)

Matriz de Rastreabilidade
Tabela que mapeia requisitos ↔ regras de negócio ↔ casos de uso ↔ componentes. Permite rastrear qualquer mudança em todas as direções.

Scheduler P0 (ver Seção 3)

Veto Autônomo (ver Seção 2)

---

13. ÍNDICE ALFABÉTICO

Para consulta rápida, lista de todos os termos em ordem alfabética, com indicação de categoria:

Termo Categoria
Adam (Otimizador) Core Neural — Treinamento
Aer Sótão Quântico
Agência Persona e Domínio
Algoritmo de Grover Sótão Quântico
Algoritmo de Shor Sótão Quântico
Analytics Ecossistema
ARCA Ecossistema
Attention (Self-Attention) Core Neural — Arquiteturas
Avatar Interface e Voz
Backpropagation Core Neural — Treinamento
Batch Core Neural — Treinamento
Bias Core Neural — Fundamentos
BPE 16k Embeddings e Linguagem
BPTT (Backpropagation Through Time) Core Neural — Treinamento
C++ C++ e Engenharia
C++20 C++ e Engenharia
Casa (Virtual) Persona e Domínio
Caso de Uso (UC) Framework de Requisitos
Checkpoint NATC v1 Core Neural — Treinamento
Circuito Quântico Sótão Quântico
CMake C++ e Engenharia
Corredor Arquitetura e Infraestrutura
Corpus Embeddings e Linguagem
Cross-Entropy Core Neural — Treinamento
CUDA C++ e Engenharia
Data Parallel (DP) Core Neural — Treinamento
Decoerência Sótão Quântico
Deep Learning Core Neural — Arquiteturas
Dropout Core Neural — Treinamento
Early Stopping Core Neural — Treinamento
Ecossistema Ecossistema
EditeCC Ecossistema
Embedding Embeddings e Linguagem
Entrelaçamento Sótão Quântico
Época (Epoch) Core Neural — Treinamento
Estado Próprio Persona e Domínio
Event Bus Arquitetura e Infraestrutura
Evento Arquitetura e Infraestrutura
Expert de Identidade Core Neural — Arquiteturas
Feed-Forward Core Neural — Arquiteturas
Felix Persona e Domínio
Ferramenta Externa Arquitetura e Infraestrutura
Forward Pass Core Neural — Treinamento
Função Controlada Arquitetura e Infraestrutura
Função de Ativação Core Neural — Fundamentos
Função de Perda Core Neural — Treinamento
FURPS+ Framework de Requisitos
GitNexus Ecossistema
Google Test C++ e Engenharia
Gradiente Descendente Core Neural — Treinamento
Hadamard (Porta) Sótão Quântico
He (Inicialização) Core Neural — Treinamento
HouseStateMap Arquitetura e Infraestrutura
IAgato Persona e Domínio
IBM Quantum Sótão Quântico
Inicialização de Xavier Core Neural — Treinamento
LSTM Core Neural — Arquiteturas
Leaky ReLU Core Neural — Fundamentos
Lip Sync Interface e Voz
llama.cpp C++ e Engenharia
LLM Core Neural — Arquiteturas
Manus Ecossistema
Matriz de Rastreabilidade Framework de Requisitos
Memory Leak C++ e Engenharia
Metais Estranhos Sótão Quântico
MLP Core Neural — Arquiteturas
MoE Hierárquica 8x8 Core Neural — Arquiteturas
MoSCoW Framework de Requisitos
Motor de Luz Sótão Quântico
MSE Core Neural — Treinamento
Natacha Persona e Domínio
Negative Sampling Embeddings e Linguagem
Neurônio (Artificial) Core Neural — Fundamentos
nlohmann/json C++ e Engenharia
Normalização em Lote Core Neural — Treinamento
OpenCode Ecossistema
Otimizador Adam Core Neural — Treinamento
Overfitting Core Neural — Treinamento
Perceptron Core Neural — Fundamentos
Perfil de Escopo Arquitetura e Infraestrutura
Perplexidade Core Neural — Treinamento
Peso Core Neural — Fundamentos
Ponteiro Inteligente C++ e Engenharia
Porta CNOT Sótão Quântico
Porta de Fase Sótão Quântico
QPU Sótão Quântico
Qiskit Sótão Quântico
QUANTUM_REQUEST Sótão Quântico
Qubit Sótão Quântico
Quantização Mista (8-bit/4-bit) C++ e Engenharia
RAII C++ e Engenharia
Regra de Negócio (RN) Framework de Requisitos
ReLU Core Neural — Fundamentos
Requisito Funcional (RF) Framework de Requisitos
Requisito Não-Funcional (RNF) Framework de Requisitos
RNN Core Neural — Arquiteturas
Rodrigo Pereira Persona e Domínio
Ruído Quântico como Sinal Sótão Quântico
Scheduler P0 Arquitetura e Infraestrutura
Segmentation Fault C++ e Engenharia
Self-Attention Core Neural — Arquiteturas
Sentinel Ecossistema
Shards uint16 Embeddings e Linguagem
shared_ptr C++ e Engenharia
Sigmoid Core Neural — Fundamentos
Similaridade por Cosseno Embeddings e Linguagem
Skip-gram Embeddings e Linguagem
SLM Core Neural — Arquiteturas
Softmax Core Neural — Fundamentos
SonarCloud Ecossistema
Sótão Quântico Sótão Quântico
STT Interface e Voz
Superposição Sótão Quântico
Taxa de Aprendizado Core Neural — Treinamento
Tensor Core Neural — Fundamentos
Token Embeddings e Linguagem
Tokenização Embeddings e Linguagem
Tokenizer Embeddings e Linguagem
Transformer Core Neural — Arquiteturas
TTS Interface e Voz
Underfitting Core Neural — Treinamento
unique_ptr C++ e Engenharia
VCS Persona e Domínio / Interface e Voz
Veto Autônomo Persona e Domínio
Viseme Interface e Voz
Vocabulário Embeddings e Linguagem
weak_ptr C++ e Engenharia
Word2Vec Embeddings e Linguagem
XOR Core Neural — Fundamentos

---

"Você não está construindo apenas uma IA. Está construindo um mundo."

— Documento de Especificação, Projeto Natacha — Arquitetura de Alma.



