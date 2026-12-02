# Corpus aprovado da fase 6 (14 arquivos)

Pasta de entrada do `scripts/treino/montar_treino_final.py` (`--lore-dir`).
Contém exatamente os **14 arquivos aprovados** documentados em
`docs/arquitetura/corpus_fase6.md` (seções 3, 4.2, 4.3 e 5).

## Totais

- **14 arquivos**
- **1.574 linhas não vazias**
- **39.692 palavras**

## Proveniência

| Origem | Arquivos | Observação |
|---|---|---|
| `dados/embeddings/acentuado/fase6/` | 12 | Versão com acentos/nomes/capitalização da limpeza mínima (seção 4.2). |
| `dados/embeddings/rascunho/fase6/churrasco_familia.txt` | 1 | Versão aprovada em 2026-11-21 (34 parágrafos / 3.555 palavras). **Não** usar a cópia antiga de `limpo/fase6/` (5.062 palavras). |
| `dados/embeddings/original/cenas_cotidianas/recusas_eticas_reeescrita.txt` | 1 | Reescrita aprovada em 2026-11-21 (22 parágrafos / 1.510 palavras). |

Fora do conjunto (correto): `cenas_casa_rotina` e `visitas_externas` seguem em
revisão e não entram nesta pasta.

## Hashes (sha256)

| Arquivo | sha256 | Palavras |
|---|---|---:|
| `almoco_domingo.txt` | `c732d8379236c22d0d8ab61069532f6eca34c3645d6b1782ac9614cc8d6db391` | 5.442 |
| `aniversario_primeiro_neoronio.txt` | `ab9d0983980e94820a24836351ad0d4954d5b90be451b85c125b26468856b07a` | 1.704 |
| `casa_e_rotina.txt` | `22280472f64c6d773fe7409e0265b5ce3c12f2d97baa48b357563c315e6f0323` | 2.203 |
| `churrasco_familia.txt` | `4a0c04195b3f2d229bda3e5178e720ad2737ec326ef0f8e18d20122932662789` | 3.555 |
| `corpus_original.txt` | `7f3d3526052dd4624e55d7d749c5fa9107e3a4ce880e1f3fc029e694fd78475a` | 3.740 |
| `emocional_e_ciencia.txt` | `e0d86b6f033660d2b89aa10797596893088868e006fa83165634e50be500678e` | 4.380 |
| `eventos_e_aprendizado.txt` | `41e5a68a9a06b53df9f2ccb14260ba96d21e34f736b57e1ad60f0961ae9df265` | 2.239 |
| `festa_junina.txt` | `bc0acb91ae81215ff28d19c3dd27a65b58c49aa13aba6633c1a4fe6293c79e40` | 942 |
| `natal.txt` | `eb12b3027a4a6a3e6ce063b1c891746a3cd0e2d1b43ace905abdfb0c974f59cb` | 898 |
| `noite_da_leitura.txt` | `5acb1b839f6691a48a84abec17f63f5032f9bf9e42b4737198310084f35cff26` | 1.692 |
| `noite_de_musica.txt` | `a2840d92c0a655afa0feb463d3cfaffdc3bf92e56b9794ba7c7daf485c819b4d` | 1.966 |
| `recusas_eticas_reeescrita.txt` | `f65df9ff58c85f2489b2c9b35eb49fb543b93b7d2a2edafbc2823a4fd1e319bc` | 1.510 |
| `secao_pipoca.txt` | `2f31f4dac85283ba69cea255896771796b996b325223c7d42f7cb818d4b5ee26` | 5.490 |
| `trabalho_e_projetos.txt` | `bda9d7b3f48927553c3a8f85040b82e0f63a03d4525f3a89a1950007ff33217f` | 3.931 |

## Regerar o corpus de treino

```bash
python3 scripts/treino/montar_treino_final.py \
  --gigaverbo dados/embeddings/limpo/gigaverbo_50M_limpo.txt \
  --lore-dir dados/embeddings/aprovado/fase6 \
  --saida dados/embeddings/treino_final.txt \
  --max-gigaverbo-tokens 5000000
```
