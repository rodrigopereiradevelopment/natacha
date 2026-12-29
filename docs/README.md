# Documentação — Projeto Natacha

Índice de navegação da documentação canônica do projeto, organizada pelo padrão **Spec-Driven Development (SDD)**.

---

## 📁 Visão (`docs/visao/`)

Documentos de lore, persona, visão de produto e arquitetura conceitual.

| Arquivo | Conteúdo |
|---------|----------|
| [`visao/personalidade.md`](visao/personalidade.md) | Diretrizes da persona da Natacha (v3.1) |
| [`visao/familia.md`](visao/familia.md) | Árvore genealógica de IAs e relações familiares |
| [`visao/roadmap.md`](visao/roadmap.md) | Roadmap de desenvolvimento (fases, marcos, calendário) (v3.4) |
| [`visao/casa.md`](visao/casa.md) | Metáfora da Casa e isomorfismo hardware ↔ cômodo (v2.1) |
| [`visao/felix.md`](visao/felix.md) | Conceito e comportamento do Félix / IAgato (v2.2) |
| [`visao/quantum_theory.md`](visao/quantum_theory.md) | Pesquisa sobre computação quântica e Sótão Quântico (v2.1) |
| [`visao/glossario.md`](visao/glossario.md) | Termos técnicos e glossário do projeto (v2.3) |
| [`visao/dialogos_canonicos.md`](visao/dialogos_canonicos.md) | Frases canônicas e diálogos da persona |
| [`visao/mobile_first.md`](visao/mobile_first.md) | Visão mobile-first do projeto |
| [`visao/monetizacao.md`](visao/monetizacao.md) | Estratégia de monetização e tiers de negócio |

---

## 📁 Requisitos (`docs/requisitos/`)

Especificação formal de requisitos funcionais, não-funcionais e regras de negócio.

| Arquivo | Conteúdo |
|---------|----------|
| [`requisitos/requisitos-gerais.md`](requisitos/requisitos-gerais.md) | Requisitos funcionais, não-funcionais, RN e matriz de rastreabilidade (v3.2) |
| [`requisitos/requisitos-futuro.md`](requisitos/requisitos-futuro.md) | Requisitos experimentais / longo prazo (MoE 8x8, Multimodal, Controle Motor) |
| [`requisitos/data_licenses.md`](requisitos/data_licenses.md) | Licenças do corpus e do código |

---

## 📁 Arquitetura (`docs/arquitetura/`)

Especificação técnica dos componentes e integrações do sistema.

| Arquivo | Conteúdo |
|---------|----------|
| [`arquitetura/componentes.md`](arquitetura/componentes.md) | Arquitetura técnica geral dos componentes (v2.4) |
| [`arquitetura/integracoes.md`](arquitetura/integracoes.md) | Propostas de integração com ferramentas externas (v3.1) |
| [`arquitetura/agente-dev.md`](arquitetura/agente-dev.md) | Integração futura com GitNexus, SonarCloud, OpenCode e Cursor (agente desenvolvedor) |
| [`arquitetura/experimentos.md`](arquitetura/experimentos.md) | Histórico de experimentos técnicos (inclui pré-treino 16k/CUDA) |
| [`arquitetura/fase4.md`](arquitetura/fase4.md) | Documentação detalhada da Fase RNN/LSTM |
| [`arquitetura/metodologia_corpus.md`](arquitetura/metodologia_corpus.md) | Metodologia de construção do corpus |
| [`arquitetura/modo_agente.md`](arquitetura/modo_agente.md) | Especificação do Modo Agente |
| [`arquitetura/plano_50k_tokens.md`](arquitetura/plano_50k_tokens.md) | Plano de escalonamento do corpus (50k tokens — histórico) |
| [`arquitetura/plano_500k_v2.md`](arquitetura/plano_500k_v2.md) | Plano de expansão do corpus (500k tokens v2 — histórico) |
| [`arquitetura/plano_corpus_externo.md`](arquitetura/plano_corpus_externo.md) | Critérios para corpus externo |
| [`arquitetura/plano_expansao_corpus.md`](arquitetura/plano_expansao_corpus.md) | Plano de expansão do corpus |
| [`arquitetura/pretreino_16k_shards.md`](arquitetura/pretreino_16k_shards.md) | Pré-treino 16k: shards uint16, retomada, data parallel 2 GPUs, Kaggle e marcos no HF |
| [`arquitetura/treino_1b_kaggle.md`](arquitetura/treino_1b_kaggle.md) | Documento legado do fluxo `main_train_cuda` + BPE v2 (ver `pretreino_16k_shards.md` para o fluxo atual) |
| [`arquitetura/tokenizer.md`](arquitetura/tokenizer.md) | Especificação do tokenizer ICU, do BPE v2 (Fase 6) e do BPE 16k (pré-treino Fase 7) |

---

## 📊 Estado do Projeto

| Arquivo | Conteúdo |
|---------|----------|
| [`STATUS.md`](STATUS.md) | Estado real de implementação por fase (concluído / em andamento / planejado) |

---

## 🗂️ Outros documentos em `docs/`

Estes documentos permanecem na raiz de `docs/`:

| Arquivo | Conteúdo |
|---------|----------|
| `DIAGRAMAS.md` | Diagramas de classes e casos de uso |
| `LEIGOS.md` | Guia da Natacha para leigos (sem jargão técnico) |
| `REFERENCIAS.md` | Bibliografia e referências externas |
| `arquivados/` | Documentos de temas antigos movidos para o corpus |

---

> 🧑‍🏫 **Não é da área de tecnologia?** Começo pelo [Guia da Natacha para Leigos (`docs/LEIGOS.md`)](LEIGOS.md) — uma explicação simples, sem jargões técnicos, para entender o projeto do zero.
