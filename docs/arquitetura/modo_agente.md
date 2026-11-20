# Modo Agente da Natacha

> *"Antes de mexer, pergunta ao grafo. Antes de executar, pergunta o nível."*

**Status:** Proposto
**Data:** 19/11/2026
**Decisores:** Rodrigo Pereira
**Escopo:** Fase E1 (Modo Agente Desenvolvedor)

---

## 1. Contexto

A Natacha precisa operar como agente com acesso a ferramentas (terminal, arquivos, Git, compilação), no PC e no celular via Termux. O celular tem memória, CPU e permissões limitadas, e o PC é o ambiente principal de trabalho. Um agente com acesso a shell pode causar dano irreversível (ex.: `rm -rf`, `git gc --prune=now`, `git push --force`), então o acesso precisa ser graduado.

Esta decisão complementa a análise de impacto descrita na seção 7: o grafo responde *o que* uma alteração afeta; os níveis de permissão respondem *o que o agente pode fazer* sem supervisão. As duas camadas são independentes e se somam — um comando de nível 2 ainda passa pela análise de impacto antes de ser executado.

### 1.1 Requisitos relacionados

| Requisito | Relação com este ADR |
|---|---|
| RN-03 | Autoridade máxima de interrupção do Félix (Scheduler P0) — base da parada de emergência |
| RN-09 | Análise preditiva de impacto e parecer crítico antes de executar — aplicada dentro de cada nível |
| RN-10 | Veto autônomo: recusa de tarefas fúteis, antiéticas ou com impacto arquitetural negativo |
| RF-15 | Log detalhado e imutável de cada ação do Modo Agente, com timestamp |
| RF-18 | Gatilho de validação humana sempre que uma ação de alto risco for identificada |
| RF-18.1 | Bloqueio de execução quando há regressão ou quebra de contrato |
| RF-19.1 | Félix como interceptor de threads em nível P0 |
| RNF-06 | Logs append-only com validação por hash SHA-256 |

Referências: `docs/requisitos/requisitos-gerais.md`, `docs/arquitetura/agente-dev.md` e `docs/arquitetura/integracoes.md`.

---

## 2. Decisão

Adotar quatro níveis de permissão, do mais restrito ao mais amplo. Cada nível inclui os anteriores.

| Nível | Nome | O que pode fazer | Confirmação |
|---|---|---|---|
| 0 | Leitura | Ler arquivos do projeto, listar diretórios, consultar `git status`/`git log` | Não |
| 1 | Escrita controlada | Criar e editar arquivos apenas em `workspace/` ou pasta de trabalho definida | Não |
| 2 | Execução segura | Compilar, rodar testes, scripts de leitura de dados, `git add`/`git commit` local | Não |
| 3 | Execução sensível | Qualquer comando fora das listas acima | Sim, sempre |

### 2.1 Lista de comandos destrutivos (sempre nível 3)

- `rm`, `mv` sobre arquivos fora de `workspace/`
- `git push`, `git push --force`, `git reset --hard`, `git gc`, `git filter-repo`
- `git rm`, `git tag -d`, qualquer `--prune`
- Escrita em `dados/embeddings/original/` (fonte da verdade)
- Qualquer comando com `sudo`, `chmod`, `chown`

### 2.2 Regras gerais

1. O agente nunca escreve em `original/`. Só leitura.
2. Antes de qualquer operação de Git que reescreva histórico, exige backup (`cp -a .git`) confirmado pelo usuário.
3. Cada ação executada é registrada em log (`logs/agente.log`), com comando, nível e resultado.
4. O Félix (parada de emergência) interrompe qualquer execução imediatamente.
5. Erro de permissão não é contornado: o agente reporta e para.
6. Em comandos compostos (`&&`, `|`, `;`, subshells), o nível resultante é o maior entre as partes: `git status && git push` continua nível 3.
7. Caminhos são resolvidos antes da classificação: `../` e symlinks não podem escapar de `workspace/` para burlar o nível 1.

### 2.3 Ambientes

- **PC:** nível 2 por padrão; nível 3 com confirmação.
- **Celular (Termux):** nível 1 por padrão; nível 2 apenas para scripts leves. Compilação pesada e treino ficam para o PC, via SSH.

O mesmo classificador de comandos serve aos dois ambientes; o que muda é o nível padrão e o teto permitido sem confirmação.

### 2.4 Relação com o Modo Chat

O Modo Chat não executa ferramentas: ele apenas conversa e delega ao Modo Agente quando há ação. A separação está descrita em `docs/arquitetura/integracoes.md` (entrada `agent.request`). Assim, os níveis de permissão valem somente para ações originadas no Modo Agente.

---

## 3. Consequências

**Positivas:** reduz risco de perda de dados; o histórico de ações fica auditável; o mesmo modelo serve ao TCC como exemplo de segurança aplicada a agentes; a separação PC/Termux evita que o celular tente compilar ou treinar.

**Negativas:** mais atrito, porque ações de nível 3 pedem confirmação; exige manter as listas de comandos atualizadas; a classificação por prefixo de comando pode errar em casos compostos (pipes, `xargs`, subshells), o que exige testes.

---

## 4. Alternativas consideradas

- **Acesso total com confirmação em tudo:** descartado, gera fadiga e o usuário passa a confirmar sem ler.
- **Acesso só leitura:** descartado, inviabiliza o uso como agente de desenvolvimento.
- **Sandbox de container por comando:** adiado; resolve isolamento, mas não substitui a classificação de risco e adiciona dependência de Docker no Termux.

---

## 5. Pendências

- Definir o formato do `logs/agente.log` (campos, rotação e hash encadeado conforme RNF-06).
- Criar `workspace/` e `logs/` e adicioná-los ao `.gitignore` — nenhum dos dois existe hoje.
- Testar a classificação de comandos com casos conhecidos antes de habilitar nível 2.
- Definir o comportamento quando o Félix interrompe no meio de um comando de nível 3.

---

## 6. Implementação prevista

1. Classificador puro: recebe uma string de comando e devolve `0..3`, sem executar nada.
2. Testes unitários cobrindo a lista de comandos destrutivos e os casos compostos (`&&`, `|`, `;`, subshell).
3. Registro em log antes da execução, com resultado e nível.
4. Integração com o laço do agente apenas depois dos testes passarem.

O classificador ainda não existe. Este ADR fixa o contrato; a implementação é o próximo passo.

---

## 7. Análise de Impacto

> *"Antes de mexer, pergunta ao grafo."*

### 7.1 Propósito

No Modo Agente, a Natacha atua sobre o ecossistema (ARCA, EditeCC, Sentinel) de forma autônoma. Antes de executar qualquer alteração, ela:

1. Constrói um grafo de dependências do projeto
2. Rastreia o impacto em cascata
3. Emite parecer crítico (com a persona ativa)
4. Só executa se o impacto for aceitável

### 7.2 Arquitetura

- **Grafo de dependências:** adjacency list
- **Algoritmo:** BFS (busca em largura)
- **Controle de ciclos:** conjunto de visitados
- **Relatório:** arquivos afetados, nível de profundidade, caminho

### 7.3 Exemplo

Entrada: banco.ts

```text
⚠️ ATENÇÃO, RODRIGO! Mexer em 'banco.ts' tem um raio de destruição de 3 arquivo(s):

[Nível 1] -> mesas.service.ts
Caminho: banco.ts -> mesas.service.ts
[Nível 1] -> comandas.service.ts
Caminho: banco.ts -> comandas.service.ts
[Nível 2] -> mapa-mesas.component.ts
Caminho: banco.ts -> mesas.service.ts -> mapa-mesas.component.ts
```

### 7.4 Comparação com ferramentas existentes

| Feature | Cursor | OpenCode | Natacha Agente |
|---|---|---|---|
| Grafo de dependências | ✅ interno | ✅ interno | ✅ implementado |
| Análise de impacto | ✅ | ✅ | ✅ |
| Parser automático | ✅ | ✅ | ⏳ pendente |
| Persona | ❌ | ❌ | ✅ |
| Permissões em níveis | ❌ | parcial | ⏳ proposto neste ADR |

### 7.5 Roadmap

- [x] Grafo + BFS + relatório
- [ ] Detecção explícita de ciclos
- [ ] Motivo do impacto (import, chamada, herança)
- [ ] Parser automático (C++ e TypeScript)
- [ ] Sugestão de refactor
- [ ] Execução controlada (rodar testes após mudança)
- [ ] Integração com Event Bus
- [ ] Classificador de comandos por nível (seção 6)

### 7.6 Status

**Fase 8** (planejada). Primeiro protótipo existe em `src/agent/analisador_impacto.cpp`.
