# doc_train_embedding_ik.md

Última versão em: 25/09/2026

## 1. Identificação

- **Arquivo:** src/train_embedding_ik.py
- **Tipo:** Treino e persistência de dicionarios de embedding IK
- **Execução típica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo

Gerar dicts IK de conta e area para detectores que usam embeddings IK (IF, EIF, kNN e LOF), mantendo fallback robusto para OOV/AUTO.

## 3. Metodologia

1. Carrega painel_train + painel_test (a mesma base em que IF, EIF, kNN e LOF são ajustados) e prepara chaves. Lê do parquet só as colunas usadas (no_conta_5d, area_depto e as 7 features), validando o schema antes de ler os dados (coluna ausente → `KeyError` com o nome do painel). Uma conta que só aparece no teste recebe vetor próprio em vez de cair no OOV. `mont_mi_z` é obrigatório nos dois painéis (contrato de montante; sem fallback para `mont_mi_wz`).
2. Agrega perfis por entidade (media/std das 7 features + log1p(n)) em ordem canônica: entidades ordenadas (`groupby(sort=True)`) e cada coluna ordenada dentro da entidade antes de média/desvio. Como o feature map sorteia as referências por posição (`rng.choice`), a ordem de primeira aparição fazia os embeddings dependerem da ordem das linhas do painel (sem ORDER BY na ingestão): na base de 5M linhas, embaralhar as linhas dava overlap kNN@10 de 0,61 entre os dois resultados (0,37 com 200 estimadores) e max|diff| 30,9 nos vetores. Agora embaralhar dá embeddings bit a bit iguais (rodada 6, item 6).
3. Constrói o feature map do Isolation Kernel com psi resolvido por tipo de entidade (ver 6.1).
4. Se o feature map for constante (todas as partições degeneradas) ou a variância explicada da SVD for 0 → `ValueError`; nenhum dict é gravado.
5. Comprime por TruncatedSVD (mapa centralizado = PCA). Com poucas entidades o posto do mapa limita as componentes a n−1: os vetores são completados com colunas zero até IK_EMBEDDING_DIM (sempre `embedding_dim` elementos) e `svd_components_effective` fica no meta, com aviso.
6. Valida qualidade por cumvar e kNN overlap@10 com empates tratados (ver 6.2) e mede a estabilidade entre sementes (ver 6.3).
7. Gera os dicts só do painel_train (contrato C1, ver 6.4).
8. Salva dicts e meta consolidado.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| painel_train.parquet + painel_test.parquet | features escalares + chaves de conta/area (ambos obrigatórios) |
| config.py | IK_EMBEDDING_DIM, IK_N_ESTIMATORS, IK_PSI, IK_PSI_MIN, IK_MIN_LANCAMENTOS, N_JOBS |

## 5. Saídas

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| model_artifacts/dict_account_ik.json | JSON | embeddings IK por no_conta_5d + OOV/AUTO |
| model_artifacts/dict_unit_ik.json | JSON | embeddings IK por area_depto + OOV/AUTO |
| model_artifacts/dict_account_ik_train.json | JSON | idem, ajustado SO no painel_train (`paths.DICT_ACCOUNT_IK_TRAIN_PATH`; contrato C1) |
| model_artifacts/dict_unit_ik_train.json | JSON | idem para area_depto (`paths.DICT_UNIT_IK_TRAIN_PATH`) |
| model_artifacts/ik_meta.json | JSON | qualidade, estabilidade entre sementes (`accounts/units.seed_stability`), cobertura (linhas de train e test), psi_effective e svd_components_effective por tipo, bloco `train_only_dicts` (mesmas métricas dos dicts só do painel_train), `entity_order = "sorted"`, contexto de execução |

Cada dict traz em `ik_meta`: `psi_config`, `psi_min`, `psi_effective`, `svd_components` (= embedding_dim), `svd_components_effective`, `svd_explained_variance`, `knn_overlap_at_10` (null quando indefinido), `quality_ok`, `profile_panels` ("painel_train + painel_test" ou "painel_train"), `entity_order` ("sorted"), `seed_stability_knn_overlap_at_10` e `seed_stability_seeds` (null nos dicts só do painel_train).

## 6. Parâmetros relevantes

- IK_EMBEDDING_DIM: dimensao declarada dos vetores (sempre respeitada; ver passo 5).
- IK_N_ESTIMATORS e IK_PSI/IK_PSI_MIN: granularidade do feature map IK.
- IK_MIN_LANCAMENTOS: filtro de entidades raras.
- N_JOBS: paralelismo das distâncias do kNN overlap.
- Critérios de qualidade: CUMVAR_MIN=0.55, OVERLAP_MIN=0.40.

### 6.1 psi efetivo

- Fração (0 < IK_PSI < 1): `psi_eff = min(n, max(IK_PSI_MIN, round(IK_PSI·n)))`.
- Absoluto (IK_PSI >= 1): `psi_eff = min(n, IK_PSI)`.

Antes, `0.0025 × n` arredondava para 1 com menos de 600 entidades: uma única referência por partição degenera todas as partições e os embeddings ficavam constantes (zero) sem erro. O piso IK_PSI_MIN (16) evita isso; o teto n evita amostrar com reposição mais referências que entidades.

### 6.2 kNN overlap com empates

O overlap@10 compara vizinhanças por pertinência fracionária: pontos estritamente mais próximos que a k-ésima distância valem 1 e os empatados na k-ésima distância dividem as vagas restantes. O overlap é `mean_i Σ_j min(p_orig, p_emb) / k` (distâncias a menos de 1e-6 × escala são empate: os dicts guardam 6 casas e os vetores são float32). Um mapa com todas as distâncias iguais tem overlap indefinido (`null`, `quality_ok = false`); embeddings constantes sobre um mapa informativo valem o nível do acaso k/(n−1). Antes, a ordem arbitrária do desempate produzia overlap 0.8 em mapa degenerado.

### 6.3 Estabilidade entre sementes (diagnóstico)

Para contas e áreas (dicts completos), o feature map e a SVD são refeitos com `IK_RANDOM_STATE + 1` (SEED_STABILITY_OFFSET = 1, constante local) sobre os mesmos perfis, e mede-se o overlap kNN@10 (empates divididos, amostra de até 2.000 entidades) entre os embeddings das duas sementes. É só informativo (não altera `quality_ok`): impresso no console, registrado como evento JSON `train_embedding_ik - estabilidade entre sementes [<tipo>]` (com os segundos gastos) e gravado no `ik_meta` do dict e no ik_meta.json.

Medido na base sintética de 5M linhas (1.426 contas, 301 áreas) com IK_N_ESTIMATORS = 2000: overlap entre sementes 0,744 (contas) e 0,556 (áreas); o diagnóstico custa ~3,3 s (contas) + ~1,9 s (áreas) e o `main()` inteiro (dicts completos + diagnóstico + dicts só do painel_train) leva ~27 s. O custo de 2000 estimadores não é proibitivo nessa escala.

### 6.4 Dicts só do painel_train (contrato C1)

Além dos dicts completos, `main()` recalcula perfis, feature map e SVD SO com as linhas do painel_train (mesmos IK_EMBEDDING_DIM, IK_N_ESTIMATORS, IK_PSI/IK_PSI_MIN, IK_MIN_LANCAMENTOS e semente; psi resolvido pelo número de entidades do painel_train) e grava `dict_account_ik_train.json`/`dict_unit_ik_train.json` no mesmo schema. Os modelos IK (isoforest, eif, knn, lof) os usam APENAS no auxiliar do diagnóstico fora da amostra: com os dicts completos o painel_test alterava os vetores (e contas só do teste deixavam de ser OOV) no próprio diagnóstico. Ausentes, o diagnóstico usa os dicts completos e registra `holdout_ik_dicts = "train+test (otimista)"` (lado dos modelos). Os dicts só do painel_train são iguais aos dicts completos de um treino sem painel_test.

## 7. Regras de fallback

- Entidades com baixa frequência sao excluidas do treino do mapa IK.
- OOV_TOKEN recebe o centroide; AUTO_TOKEN recebe o centroide só quando não foi aprendido como área.
- Isso garante inferencia mesmo para categorias novas.
- Com menos de 2 entidades elegíveis de um tipo (ex.: uma única área) não há vizinhança a representar: todas recebem o vetor zero, com aviso (equivale a uma coluna constante nos modelos). Nenhuma conta elegível → `RuntimeError`.

## 8. Logging

- process_step: train_embedding_ik - pipeline completo.
- Avisos (partições degeneradas > 10%, colunas zero, qualidade abaixo do limiar): console + evento JSON `train_embedding_ik - aviso`.
- Estabilidade entre sementes: evento JSON `train_embedding_ik - estabilidade entre sementes [contas|areas]`.
- Em erro, inclui traceback no log e imprime a mensagem no stderr.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_train_embedding_ik.py | 45 | pipeline fim a fim; psi com piso/teto (30 e 591 entidades deixam de gerar embeddings constantes); mapa degenerado → ValueError sem gravar; dimensão declarada com colunas zero; overlap com empates; painel_test incluído; contrato mont_mi_z; linhas embaralhadas → dicts bit a bit iguais e entidades ordenadas; perfis independentes da ordem; estabilidade entre sementes no meta, no dict e no log; dicts só do painel_train (iguais ao treino sem teste, conta só do teste fora); leitura só das colunas usadas com schema validado |
