# Proposta de Mudança — registrar-geracao-400m

## Why

O change anterior `registrar-holdout-pretreino-16k` registrou o holdout
260M/270M/280M/400M (melhora monotônica), mas a saída de geração do checkpoint
de 400M ainda não estava documentada. O usuário enviou a geração do marco de
400M nos três prompts fixos (`Oi Natacha`, `Como vai`, `O que você acha`, limite
de 50 tokens) com o vocabulário BPE 16k.

## What Changes

- Registrar as três amostras de geração do checkpoint
  `ckpt_tok000400002410.bin` em `docs/arquitetura/experimentos.md` e resumir o
  resultado nos demais documentos canônicos.
- Registrar a leitura: a geração ecoa o prompt e mistura fragmentos de
  português (inclusive jurídico, como `NO RECURSO EXTRAORDINÁRIO COM AGRAVO
  REGIMENTAL EM`) com tokens Unicode raros/estrangeiros (coreano, japonês,
  chinês, tibetano, cingalês, georgiano, cuneiforme, emoji) e pontuação
  quebrada; `Oi Natacha` e `O que você acha` compartilham o mesmo começo de
  continuação, indicando baixa sensibilidade ao prompt.
- Reafirmar que o ganho quantitativo do holdout não se traduziu em qualidade de
  diálogo e que a Fase 7 segue em andamento.
- Atualizar versões: `ROADMAP.md` → v3.6, `componentes.md` → v2.6,
  `GLOSSARIO.md` → v2.5, `LEIGOS.md` → v1.4.
- **Não alterar** código-fonte, headers, build ou scripts.

## Capabilities

### New Capabilities

Nenhuma. Mudança exclusivamente documental; `.openspec.yaml` declara
`skip_specs: true`.

### Modified Capabilities

Nenhuma. O comportamento do treinador e do chat não muda.

## Impact

- Documentos `.md`: `README.md`, `docs/STATUS.md`, `docs/LEIGOS.md`,
  `docs/README.md`, `docs/DIAGRAMAS.md`,
  `docs/requisitos/requisitos-futuro.md`,
  `docs/arquitetura/componentes.md`, `docs/arquitetura/experimentos.md`,
  `docs/arquitetura/pretreino_16k_shards.md`, `docs/visao/roadmap.md`,
  `docs/visao/glossario.md`, `AGENTS.md` e `CLAUDE.md`.
- Artefatos OpenSpec deste change.
- `log360_400.txt` e `dados/pretok_16k/` permanecem fora do Git.
- Nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou script alterado.
