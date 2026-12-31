# Proposta de Mudança — registrar-decisao-pretreino-400m

## Why

O usuário consolidou observações do Gemini e do Claude sobre a “Decisão de
Pré-Treino — Natacha (Marco 400M)”. Elas incluem números históricos de 300M e
350M (`avaliacao_holdout.tsv`) que não estavam registrados e precisavam entrar
no repositório com as correções pedidas pelo Claude antes de virarem
documentação canônica: origem dos marcos, lacunas de medição, unidade de
referência e limiares provisórios. Sem isso, o log de experimentos e o README
ficariam sem a decisão de continuidade rumo a 1,5B ou poderiam apresentar
300M/350M como se fossem da mesma auditoria pareada.

## What Changes

- Adicionar a seção “Decisão de Pré-Treino — Natacha (Marco 400M)” em
  `docs/arquitetura/experimentos.md`, com:
  - tabela de holdout 260M–400M;
  - origem explícita de cada marco: 260M/270M/280M/400M são da auditoria
    pareada (2 GPUs T4, `mix_holdout.txt`, `vocab_16k.json` com SHA-256
    `53f9bb122f209ff02bf246a4201f7ca40ffd760dcca5a9ee37151bbe88721b3c`);
    300M/350M são histórico (`avaliacao_holdout.tsv`), **não pareado** com a
    auditoria (arquivo não localizado; mesmo holdout/vocab/GPU não confirmados);
  - lacunas de medição explicitadas e salto direto 280M→400M (`+120M` tokens,
    Δ bruto `-0,17108`, ≈`-0,143/100M`) anotado;
  - coluna `/100M` rotulada como **normalização proporcional**, não medição
    direta;
  - nota de que a soma dos três intervalos
    (`-0,04055 + -0,081 + -0,04953 = -0,17108`) fecha com o salto direto
    280M→400M (consistência aritmética, sem confirmar pareamento);
  - fato observado na geração do 400M com parâmetros da rodada (`vocab_sha256`,
    `max_tokens=50`, `seed=42`, `temp=0,8`, `top_k` ausente/ilimitado);
  - hipóteses em aberto (prior/condicionamento fraco, teste de separação
    variando seed/temperatura com mesmo prompt/vocab_hash, cauda ruidosa do BPE
    16k, métrica proposta de fração não-ASCII) marcadas como hipóteses, não
    conclusões;
  - critério **provisório, a calibrar** para o próximo corte rumo a 1,5B:
    piso de triagem de queda `<= -0,04` por 50M–100M tokens, `< ~0,015` por
    100M como sinal de achatamento e redução progressiva de tokens
    não-ASCII/lixo em amostras pareadas.
- Adicionar resumo da decisão com ponteiro para `experimentos.md` no
  `README.md`.
- Adicionar ressalva de pareamento e ponteiro para o critério provisório em
  `docs/arquitetura/pretreino_16k_shards.md`.
- Criar este change OpenSpec (`skip_specs: true`).
- **Não alterar** código-fonte, headers, build ou scripts.

## Capabilities

### New Capabilities

Nenhuma. Mudança exclusivamente documental; `.openspec.yaml` declara
`skip_specs: true`.

### Modified Capabilities

Nenhuma. O comportamento do treinador, da avaliação holdout e do chat não muda.

## Impact

- Documentos `.md`: `README.md`, `docs/arquitetura/experimentos.md` e
  `docs/arquitetura/pretreino_16k_shards.md`.
- Artefatos OpenSpec deste change.
- `log360_400.txt` e `dados/pretok_16k/` permanecem fora do Git.
- Nenhum `.cpp`, `.h`, `.cu`, `CMakeLists.txt` ou script alterado.
