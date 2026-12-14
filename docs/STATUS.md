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
| Tokenizer BPE 16k (pré-treino) | Concluída | `vocab_16k.json` com `unk=0, bos=1, eos=2, pad=3, user=4, assistant=5`; treinado em amostra de 399,8 MB (Carolina 55% + Madras1 real 45%) |
| Paridade C++ ↔ sentencepiece | Concluída | 99,998% (631.048/631.059 linhas idênticas); NFKC próprio em `src/embeddings/nfkc.hpp` com tabelas geradas |
| Corpus de pré-treino 1,5B tokens | Concluído (dados fora do Git) | `dados/corpus_mix/mix_treino.txt`: 3.964.434 linhas, 846.377.277 palavras, ~1.500.000.000 tokens; boilerplate 1,05%; duplicatas 0,255% |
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

## Corpus de pré-treino (mix 1,5B)

Fontes: Carolina (wik/leg/jud/uni/soc/pub) 55% + Madras1 real filtrado 45%; `dat` fora e legislativo capado em 20% do orçamento Carolina (usado 11,9%).

- `dados/corpus_mix/mix_treino.txt` — 3.964.434 linhas, 846.377.277 palavras, ~1,5B tokens, linhas empacotadas em ~448 tokens BPE (5,2 GB). SHA-256 `b44b0fa827effc26edcf04680cf5e483f6d9cfdfee0ebf6331b9cc2a2387c93e`.
- `dados/corpus_mix/mix_holdout.txt` — 1.370 linhas, 282.350 palavras. SHA-256 `ed1dc326ccdbc31de3ebb6d17b5efdd9bdca0a5c51dfa7049ca8af3d297d9e85`.
- Auditoria: boilerplate 1,05% (treino) e 0,15% (holdout), limite 5%; duplicatas exatas 0,255% no treino.
- Tokens/palavra medidos por fonte (BPE 16k): 1,71 (madras1) a 1,85 (jud); `<unk>` ≤ 0,071%.
- Os textos e a amostra do tokenizer ficam fora do Git (`.gitignore`); entram apenas metadados, `mix_meta.json`, auditorias e hashes.

### Tokenizer e paridade

- `dados/embeddings/bpe_16k/`: `bpe_16k.model`, `vocab_16k.json`, `vocab.json`, `merges.txt`, `vocab.meta.json`, `sha256.txt` (versionados); `amostra_tokenizer_16k.txt` (400 MB) fica fora.
- `src/embeddings/nfkc.hpp` reproduz o `nmt_nfkc` do sentencepiece: tabelas `nfkc_tabela.hpp` geradas por `scripts/dados/gerar_nfkc_header.py`, mais `nfkc_overrides.json` (46 exceções) e `nfkc_comp_excl.json` (261 composições não aplicadas).
- Paridade medida em `scripts/treino/validar_bpe_cpp.py`: 99,998% na amostra inteira (11 divergências restantes em texto hebraico/árabe).

## Validações da Fase 6

- `chat_cli.cpp` compila com `g++` 13.3 e pelo alvo CMake `natacha_chat` (`exit 0`).
- Erros de pesos inválidos, ausentes, não-NATC ou com vocabulário incompatível retornam `exit 1`; flags/parâmetros inválidos retornam `exit 2`.
- Entradas de 2000/3000 caracteres, EOF (`Ctrl+D`) e `Ctrl+C` são tratadas; encerramento com `exit 0`.
- A geração foi exercitada com os seis checkpoints acima (`exit 0`). As saídas continuam incoerentes; não há conclusão de qualidade de diálogo.
- O paralelismo multi-thread em CPU foi encerrado nesta etapa devido ao teto térmico observado.

**Nota:** Este STATUS.md reflete o estado real do repositório. Documentos canônicos podem conter visões de longo prazo, mas apenas o acima é o estado de implementação real.
