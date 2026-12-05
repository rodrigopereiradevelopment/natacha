# Sessão de fechamento — fase 6 (2026-11-19)

## O que foi commitado hoje (não há treino, não há alteração de corpus)

Dois commits em `main`, avançando de `b95a70f` para `4db3b0e`:

### Commit 1 — `a97992f`
`docs/arquitetura/corpus_fase6.md` + `scripts/normalizacao/limpar_cenas_fase6.py`

- Manifesto da fase 6: 13 arquivos aprovados (1.568 linhas / 39.689 palavras / 905 falas de diálogo estrito).
- `recusas_eticas`, `visitas_externas` e `cenas_casa_rotina` em `revisar` (fora da fase 6).
- Hashes dos 13 aprovados e 6 hashes de controle registrados na seção 4.
- Reprodutibilidade de `trabalho_e_projetos`: fonte + script + cópia usada + comando exato.
- Checagem de abertura no conjunto (nenhuma abertura acima de 10%), política de mistura 50/50 por palavras, pipeline de limpeza mínima e holdout de validação de 10%.
- Script `limpar_cenas_fase6.py` remove cabeçalhos `CENA N`; reproduz cópias limpas conhecidas (hashes `4e4a22e1…` e `d8bc2863…`).

### Commit 2 — `4db3b0e`
`dados/embeddings/README.md`

- Nota de fixture: corpus histórico da fase 3 (`acentuado/corpus_natacha_acentuado.txt`, 3.417 linhas / 164.373 palavras, hash `ef2c1c80…`) congelado, fora do treino da fase 6.

## Estado dos hashes (recalculados nesta sessão)

Todos os 19 hashes do manifesto conferem (arquivo | hash esperado | hash atual | status):

| Arquivo | Hash esperado | Hash atual | Status |
|---|---|---|---|
| casa_e_rotina | 22280472f64c6d773fe7409e0265b5ce3c12f2d97baa48b357563c315e6f0323 | 22280472f64c6d773fe7409e0265b5ce3c12f2d97baa48b357563c315e6f0323 | OK |
| emocional_e_ciencia | e0d86b6f033660d2b89aa10797596893088868e006fa83165634e50be500678e | e0d86b6f033660d2b89aa10797596893088868e006fa83165634e50be500678e | OK |
| eventos_e_aprendizado | 41e5a68a9a06b53df9f2ccb14260ba96d21e34f736b57e1ad60f0961ae9df265 | 41e5a68a9a06b53df9f2ccb14260ba96d21e34f736b57e1ad60f0961ae9df265 | OK |
| festa_junina | bc0acb91ae81215ff28d19c3dd27a65b58c49aa13aba6633c1a4fe6293c79e40 | bc0acb91ae81215ff28d19c3dd27a65b58c49aa13aba6633c1a4fe6293c79e40 | OK |
| natal | eb12b3027a4a6a3e6ce063b1c891746a3cd0e2d1b43ace905abdfb0c974f59cb | eb12b3027a4a6a3e6ce063b1c891746a3cd0e2d1b43ace905abdfb0c974f59cb | OK |
| noite_da_leitura | 5acb1b839f6691a48a84abec17f63f5032f9bf9e42b4737198310084f35cff26 | 5acb1b839f6691a48a84abec17f63f5032f9bf9e42b4737198310084f35cff26 | OK |
| noite_de_musica | a2840d92c0a655afa0feb463d3cfaffdc3bf92e56b9794ba7c7daf485c819b4d | a2840d92c0a655afa0feb463d3cfaffdc3bf92e56b9794ba7c7daf485c819b4d | OK |
| trabalho_e_projetos (cópia usada) | 4e4a22e102c60b118b015f9a15c3b8fbb471ebb757c1626c5b3c17a75bd52f70 | 4e4a22e102c60b118b015f9a15c3b8fbb471ebb757c1626c5b3c17a75bd52f70 | OK |
| aniversario_primeiro_neoronio | ab9d0983980e94820a24836351ad0d4954d5b90be451b85c125b26468856b07a | ab9d0983980e94820a24836351ad0d4954d5b90be451b85c125b26468856b07a | OK |
| almoco_domingo | c732d8379236c22d0d8ab61069532f6eca34c3645d6b1782ac9614cc8d6db391 | c732d8379236c22d0d8ab61069532f6eca34c3645d6b1782ac9614cc8d6db391 | OK |
| churrasco_familia | 047ef2d19ab39c00da2f9e527cacaa76a610cec7e416179ecf5357cd8f2561ba | 047ef2d19ab39c00da2f9e527cacaa76a610cec7e416179ecf5357cd8f2561ba | OK |
| secao_pipoca | 2f31f4dac85283ba69cea255896771796b996b325223c7d42f7cb818d4b5ee26 | 2f31f4dac85283ba69cea255896771796b996b325223c7d42f7cb818d4b5ee26 | OK |
| corpus_original | 7f3d3526052dd4624e55d7d749c5fa9107e3a4ce880e1f3fc029e694fd78475a | 7f3d3526052dd4624e55d7d749c5fa9107e3a4ce880e1f3fc029e694fd78475a | OK |
| trabalho _e_projetos (fonte, com CENA) | fa3e3665a5a7591723fc48018b389521b6782667a53e371668774744be699f23 | fa3e3665a5a7591723fc48018b389521b6782667a53e371668774744be699f23 | OK |
| cenas_casa_rotina (fonte, com CENA) | c6324b7c685accadda7ea67843ce095f18d5b917c79e0a824307b55c647e08cb | c6324b7c685accadda7ea67843ce095f18d5b917c79e0a824307b55c647e08cb | OK |
| cenas_casa_rotina (cópia limpa, revisar) | d8bc286359a047793e93d5e85dbfb896d51ded8ed107c7ce0905bafad9f81a8d | d8bc286359a047793e93d5e85dbfb896d51ded8ed107c7ce0905bafad9f81a8d | OK |
| visitas_externas (revisar) | 0c03e6d12702f54f226e543f82e54705631ae3aaf0b8e7f29a87016b05fcb7a9 | 0c03e6d12702f54f226e543f82e54705631ae3aaf0b8e7f29a87016b05fcb7a9 | OK |
| recusas_eticas (revisar) | 7ce60cc4f684914149497a7078dc56bfbdfef091f60c1699b91755c11f664639 | 7ce60cc4f684914149497a7078dc56bfbdfef091f60c1699b91755c11f664639 | OK |
| corpus histórico da fase 3 | ef2c1c805f72f0bf22264878593daf0fdc0b386a47c5c5798c3235f82a17f53d | ef2c1c805f72f0bf22264878593daf0fdc0b386a47c5c5798c3235f82a17f53d | OK |

Resultado: 19/19 conferem. Nenhuma divergência.

## Estado da árvore de trabalho

- `main` em `4db3b0e`.
- Tracked files: sem modificações pendentes (árvore limpa).
- Untracked (não staged): `dados/embeddings/relatorios/`, `dados/embeddings/tecnico/`, `scripts/normalizacao/formatar_corpus.py`, `scripts/normalizacao/triar_corpus.py` e este próprio arquivo `docs/arquitetura/sessao_fase6_2026-11-19.md`.
- Nada em `original/`, `limpo/` ou `acentuado/` foi modificado desde o último commit (verificado com `git diff --stat HEAD` nessas pastas: saída vazia).

## Pendências para amanhã (não executar nesta sessão)

1. Criar cópias de trabalho em `dados/embeddings/limpo/fase6/`; conferir que `trabalho_e_projetos` dá hash `4e4a22e1…`.
2. Limpeza mínima (acentos e maiúsculas de nomes) em `dados/embeddings/acentuado/fase6/`, com backup e `wc -l`.
3. Checagem de abertura no conjunto limpo: nenhuma abertura acima de ~10%.
4. Holdout de 10% por hash determinístico; lista gravada no manifesto.
5. Reescrita das 13 aberturas de `recusas_eticas` e separação das 3 linhas de rotina (linhas 8, 10 e 11).
6. Primeiro treino pequeno para validar a voz antes de fechar o sampler 50/50.

## Regras respeitadas nesta sessão

- Não rodar treino.
- Não rodar scripts de normalização.
- Não fazer push.
- Não alterar corpus nem arquivos em `original/`.
- Este arquivo fica como alteração não staged (não commitado).

## Sessão de 2026-11-22 — treino C++ de 100k tokens (registro)

- O treinador `src/embeddings/main_train_eigen.cpp` (Transformer de 4 camadas,
  256d, com atenção 2D em Eigen) rodou um treino de **100.000 tokens** de ponta
  a ponta.
- Loss de treino registrada: **8,68 → 5,76**.
- Os pesos **não** foram salvos nesse teste: o comando executado não incluía a
  flag `--save-pesos`.
- A geração no `chat_cli` ainda produz muitos tokens `<unk>` e não forma frases
  coerentes.

Este é apenas o registro do estado atual. Nenhuma conclusão de qualidade é
extraída desses números; a avaliação de perplexidade do modelo C++ no holdout
continua pendente.

## Atualização posterior — 2026-12-04

O registro acima descreve o estado de 2026-11-22 e foi **superado** pelo
fechamento da Fase 6:

- O `chat_cli.cpp` foi reescrito (commit `1e65efe`) para ler diretamente o
  binário **NATC v1**, sem depender de `output_pesos.json.json`.
- O vocabulário passou a ser o **BPE v2** (`bpe_v2/vocab.json`, 8000 tokens),
  com `<s>`, `</s>`, `<unk>`, `<pad>` e marcador `▁`.
- O chat compila por `g++` 13.3 e pelo alvo CMake `natacha_chat` (`exit 0`), e
  os testes de borda foram executados (pesos inválidos `exit 1`, flags
  inválidas `exit 2`, EOF/Ctrl+C `exit 0`).
- A geração foi exercitada com os checkpoints da Fase 6, mas as saídas
  continuam incoerentes. A qualidade de diálogo segue em aberto (Fase 7).
- O paralelismo multi-thread em CPU foi adiado: o treino sequencial atinge
  **83,0 °C** no `Package id 0` (limite `high = 85,0 °C`).

O detalhamento atualizado está em `docs/STATUS.md`,
`docs/arquitetura/experimentos.md` e no README.
