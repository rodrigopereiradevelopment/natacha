# Etapa 2 (Fase 6): Fine-Tuning de Persona a partir da Base 15M

Base: pretreino_gigaverbo_15M.bin (2ae8f2ef6441dd9358234bd1c677f71b34ac020761e1d42b596ad3aada3ba43d)
Binario: /home/rodrigo/natacha_artefatos/bin/main_train_eigen_init_pesos (-O3)
Params: --epochs 1 --batch 32 --lr 3e-4 --max-seq 128 --max-tokens 54000

| Run | Hash .bin | Persona PPL (6.020 tok) | Geral PPL (85.572 tok) |
| :--- | :--- | :---: | :---: |
| 15M base | 2ae8f2ef6441dd9358234bd1c677f71b34ac020761e1d42b596ad3aada3ba43d | 978,85 | 973,71 |
| Puro original | 106065130e3d0caed93e8a759e648106eef32fc1a08519bb7dc00daa46a09b65 | 453,16 | 1122,11 |
| Puro shuf1 | 861af33f730d8ffdb69000ced537b13b8c5e6b817e2676d1127076e6d9fd9ce7 | 448,49 | 1122,20 |
| Misto ~13,05% original | ef585086f701a699d5444ceb355bdb11b15649850df3d958c7c061cdc5e387d1 | 470,84 | 1094,21 |
| Misto ~13,05% shuf7 | 50742f0f1cff9d654948a65fa094f906d9949a0ba936716e03b763fa4f023c70 | 468,92 | 1098,03 |
| Misto ~30,07% original | d3040dc94db0067498bf75a81836f49190715a799405715dc72d1c5ab146f8f9 | 505,49 | 1048,88 |
| Misto ~30,07% shuf7 | ea1408464beada894f51c8b90549e7b1f17ccb4dcdfc7e80229cbcfddec422ca | 504,78 | 1053,86 |

## Hashes SHA-256 (Corpora e Holdouts)
- finetune_fase6_shuf1.txt: 1516d463af8035c7b03b4bfe7ce2328a8e47534fc374b46ef7cf3dd0902392cc
- finetune_misto_85p_15g.txt: a65ecfbe234f7982911864047e3774274621e8c3309c5f002be917bb66a46ac3
- finetune_misto_70p_30g.txt: e5bd3fdcfac38910b6ed69a0f066b668e08334651cb4e3c7d3db0867f383e70a
- finetune_misto_70p_30g_shuf7.txt: 24233b90693798ba7b29f43702acc6e3748e0473802c2dca8d958f5c1fd1bffd
- holdout_persona.txt: 690ff6026aa612c71b046d4d1324e0810578c13cab61559fdd1f95005d735c98
- holdout_geral.txt: 1bc335561182b8a0a8699884c41500473848fd384bec4a5477a996718b47b33c

## Limites
- Uma semente na montagem dos corpora mistos, com shuf para ordem.
- Holdouts de 157 linhas (persona) e 1.500 linhas (geral).
- Geracao ainda incoerente; artefatos (.bin, corpora, logs) fora do Git.

## Localização dos artefatos

Os `.bin` desta etapa ficam fora do Git, em
`/home/rodrigo/natacha_artefatos/fase6_pretreino_escala/` (base
`pretreino_gigaverbo_15M.bin`, `pretreino_gigaverbo_50M.bin`) e em
`/home/rodrigo/natacha_artefatos/fase6_pretreino_escala/experimentos/`
(`ft_*_15M_54k*.bin` e `ft_misto30_50M_54k_shuf7.bin`). O chat carrega esses
arquivos diretamente via `--pesos`; o formato é NATC v1 (`0x4E415443`, versão 1).
A geração continua incoerente e não é usada como critério de qualidade nesta
etapa.
