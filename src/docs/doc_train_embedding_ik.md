# doc_train_embedding_ik.md

## 1. Identificacao
- **Arquivo:** train_embedding_ik.py
- **Tipo:** Treino e persistencia de dicionarios de embedding IK
- **Execucao tipica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo
Gerar dicts IK de conta e area para detectores que usam embeddings IK (IF, EIF, kNN e LOF), mantendo fallback robusto para OOV/AUTO.

## 3. Metodologia
1. Carrega painel_train e prepara chaves.
2. Agrega perfis por entidade (media/std das 7 features + log1p(n)).
3. Construi feature map do Isolation Kernel.
4. Comprime por TruncatedSVD para IK_EMBEDDING_DIM.
5. Valida qualidade por cumvar e kNN overlap.
6. Salva dicts e meta consolidado.

## 4. Entradas

| Fonte | Conteudo |
|---|---|
| painel_train.parquet | features escalares + chaves de conta/area |
| config.py | IK_EMBEDDING_DIM, IK_N_ESTIMATORS, IK_PSI, IK_MIN_LANCAMENTOS |

## 5. Saidas

| Arquivo | Formato | Conteudo |
|---|---|---|
| src/models/artifacts/dict_account_ik.json | JSON | embeddings IK por no_conta_5d + OOV/AUTO |
| src/models/artifacts/dict_unit_ik.json | JSON | embeddings IK por area_depto + OOV/AUTO |
| src/models/artifacts/ik_meta.json | JSON | qualidade, cobertura e contexto de execucao |

## 6. Parametros relevantes
- IK_EMBEDDING_DIM: dimensao alvo.
- IK_N_ESTIMATORS e IK_PSI: granularidade do feature map IK.
- IK_MIN_LANCAMENTOS: filtro de entidades raras.
- Criterios de qualidade: CUMVAR_MIN=0.55, OVERLAP_MIN=0.40.

## 7. Regras de fallback
- Entidades com baixa frequencia sao excluidas do treino do mapa IK.
- OOV_TOKEN e AUTO_TOKEN recebem vetor de centroide.
- Isso garante inferencia mesmo para categorias novas.

## 8. Logging
- process_step: train_embedding_ik - pipeline completo.
- Em erro, inclui traceback no log.

## 9. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_train_embedding_ik.py | 1 | pipeline fim a fim com geracao de dicts e meta |
