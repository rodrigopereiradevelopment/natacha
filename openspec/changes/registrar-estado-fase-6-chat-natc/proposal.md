# Proposta de Mudança — registrar-estado-fase-6-chat-natc

## Why

O estado real do projeto avançou para a **Fase 6 como pipeline** (Transformer completo, treino, checkpoints NATC v1 e chat de terminal com BPE v2), mas esse fechamento ainda não está formalizado em um change OpenSpec. O grafo do GitNexus estava 14 commits atrás do HEAD (`1e65efe`) e alguns documentos remanescentes ainda descrevem o chat antigo, versões anteriores dos documentos canônicos ou o Transformer como trabalho futuro.

Sem um registro único e verificável, a documentação volta a divergir do código e passa a contar uma história diferente da implementação real.

## What Changes

- Registrar a Fase 6 como **concluída como pipeline**, não como qualidade de diálogo concluída.
- Documentar o formato binário **NATC v1**: `magic = 0x4E415443`, `version = 1`, `vocab=8000`, `dim=256`, `layers=4`, `max_seq=128`, `ff=1024`, `58.371.176` bytes.
- Documentar o **BPE v2** (`holdout/fase6/bpe_v2/vocab.json`, 8000 tokens, `<unk>=0`, `<s>=1`, `</s>=2`, `<pad>=3`, marcador `▁` como sufixo).
- Documentar o **chat de terminal** (`chat_cli.cpp` / alvo `natacha_chat`): flags `--pesos`, `--vocab`, `--max-tokens`, `--temp`, `--top-k`, `--seed`, `--help`; comandos `ajuda`, `sair`, `limpar`, `temperatura`, `debug`; limite de 2048 caracteres por linha e histórico de 4096 tokens.
- Registrar as validações já executadas: compilação por `g++` 13.3 e CMake, testes de borda (`exit 0/1/2`), geração com os seis checkpoints e `--save-every` atômico.
- Registrar que a **geração continua incoerente** e que a qualidade de diálogo é escopo da **Fase 7**.
- Registrar o **teto térmico de 83,0 °C** no `Package id 0` (`high = 85,0 °C`) e a decisão de **adiar o paralelismo multi-thread em CPU** nesta etapa.
- Registrar que os checkpoints `.bin` ficam **fora do Git**, em `/home/rodrigo/natacha_artefatos/`.
- Corrigir os documentos remanescentes mapeados no `design.md` (chat antigo em `dados/embeddings/README.md`, versões canônicas em `fase4.md`, dimensão do Transformer no `glossario.md`; avaliar `DIAGRAMAS.md` e o critério de aceite do RF-34).
- **Não alterar** código-fonte, headers ou build (`.cpp`, `.h`, `CMakeLists.txt`).

## Capabilities

### New Capabilities

Nenhuma. Esta é uma mudança exclusivamente documental: não introduz nem altera comportamento de sistema. O `.openspec.yaml` declara `skip_specs: true`.

### Modified Capabilities

Nenhuma. O comportamento do Transformer, do treino e do chat não muda; apenas o registro documental do estado atual.

## Impact

- Arquivos de documentação `.md`: `README.md`, `docs/STATUS.md`, `docs/visao/roadmap.md`, `docs/arquitetura/*`, `docs/LEIGOS.md`, `docs/README.md`, `AGENTS.md`, `CLAUDE.md` e documentos remanescentes listados no design.
- Artefatos OpenSpec deste change (`proposal.md`, `design.md`, `tasks.md` e `.openspec.yaml`).
- Nenhum arquivo `.cpp`, `.h` ou `CMakeLists.txt`.
- Nenhum `git add` ou `git commit` é executado nesta etapa; o usuário revisa e commita a documentação separadamente.
