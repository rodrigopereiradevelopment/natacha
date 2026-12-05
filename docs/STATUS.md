STATUS — PROJETO NATACHA

Estado real do documento em Dezembro/2026. Este arquivo lista o que está concluído, em andamento e planejado — sem documentar o futuro como se já existisse.

| Item | Status | Observações |
|------|--------|-------------|
| Fase 1 — Word Embeddings (Skip-gram) | Concluída | Corpus v39, 64 dimensões |
| Fase 2 — Neurônio Perceptron | Concluída | Treinamento OR lógico |
| Fase 3 — Escalonamento do Corpus | Concluída | 10,7M tokens, 72.075 palavras |
| Fase 4 — RNN/LSTM + BPTT | Concluída | Perplexidade 884,5 → 176,7 |
| Fase 5 — Self-Attention | Concluída | Attention, MHA, LayerNorm e FeedForward; backward validado por gradiente numérico (erro < 1e-9) |
| Fase 6 — Transformer | Concluída (pipeline) | Modelo completo com embeddings posicionais, cabeça de saída, treino, `--init-pesos` e checkpoints atômicos (`--save-every`); geração ainda incoerente |
| Chat CLI (`chat_cli.cpp` / `natacha_chat`) | Concluída | C++17; leitura direta NATC v1 (`0x4E415443`), BPE v2 (8000 tokens), flags `--pesos/--vocab/--max-tokens/--temp/--top-k/--seed`, banner e validação de entrada |
| Benchmark térmico / paralelismo CPU | Adiado nesta etapa | Treino sequencial (1 thread) atinge 83,0 °C no `Package id 0`; limite `high = 85,0 °C` da máquina. Multi-threading em CPU descartado por ora |
| Fase 7 — SLM (Small Language Model) | Planejada | 10M–50M parâmetros; foco em qualidade de geração |
| Fases 8 a 10 | Planejadas / Longo Prazo | Escala GPU, Sótão Quântico, LLM Completa |
| Fase A — Persona | Documentada, implementação pendente | PERSONALIDADE.md v3.1 |
| Fase C — Félix | Documentado, implementação pendente | FELIX.md v2.2 |
| Fase D — Casa | Documentado, implementação pendente | CASA.md v2.1 |
| Fase E — Integrações / Modo Agente | Especificada no Roadmap, não implementada | INTEGRACOES.md v3.1 |
| Fase E1 — Modo Agente Desenvolvedor | Planejada | Análise de impacto com GitNexus/SonarCloud |
| Fase E2 — Modo Agente Multimodal | Planejada / Longo Prazo | Visão, imagem, vídeo, slides |

## Artefatos de pesos

Os checkpoints `.bin` não são versionados. Ficam em `/home/rodrigo/natacha_artefatos/` e são carregados pelo chat via `--pesos`:

- `fase6_encadeamento_smoke/ft_encadeado.bin` — fine-tune encadeado com `--init-pesos`.
- `fase6_encadeamento_smoke/ft_do_zero.bin` — fine-tune do zero.
- `fase6_pipeline_3_4M/pretreino_geral_1epoca_pesos.bin` — pré-treino intermediário de 1 época.
- `fase6_pretreino_escala/pretreino_gigaverbo_15M.bin` — pré-treino GigaVerbo 15M.
- `fase6_pretreino_escala/pretreino_gigaverbo_50M.bin` — pré-treino GigaVerbo 50M.
- `fase6_pretreino_escala/experimentos/ft_misto30_50M_54k_shuf7.bin` — fine-tune misto sobre a base 50M (`shuf7`).

## Validações da Fase 6

- `chat_cli.cpp` compila com `g++` 13.3 e pelo alvo CMake `natacha_chat` (`exit 0`).
- Erros de pesos inválidos, ausentes, não-NATC ou com vocabulário incompatível retornam `exit 1`; flags/parâmetros inválidos retornam `exit 2`.
- Entradas de 2000/3000 caracteres, EOF (`Ctrl+D`) e `Ctrl+C` são tratadas; encerramento com `exit 0`.
- A geração foi exercitada com os seis checkpoints acima (`exit 0`). As saídas continuam incoerentes; não há conclusão de qualidade de diálogo.
- O paralelismo multi-thread em CPU foi encerrado nesta etapa devido ao teto térmico observado.

**Nota:** Este STATUS.md reflete o estado real do repositório. Documentos canônicos podem conter visões de longo prazo, mas apenas o acima é o estado de implementação real.
