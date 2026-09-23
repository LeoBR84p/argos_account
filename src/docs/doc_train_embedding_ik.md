# doc_train_embedding_ik.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/train_embedding_ik.py
- **Tipo:** Treino e persistência de dicionarios de embedding IK
- **Execução típica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo

Gerar dicts IK de conta e area para detectores que usam embeddings IK (IF, EIF, kNN e LOF), mantendo fallback robusto para OOV/AUTO.

## 3. Metodologia

1. Carrega painel_train + painel_test (a mesma base em que IF, EIF, kNN e LOF são ajustados) e prepara chaves. Uma conta que só aparece no teste recebe vetor próprio em vez de cair no OOV. `mont_mi_z` é obrigatório nos dois painéis (contrato de montante; sem fallback para `mont_mi_wz`).
2. Agrega perfis por entidade (media/std das 7 features + log1p(n)).
3. Constrói o feature map do Isolation Kernel com psi resolvido por tipo de entidade (ver 6.1).
4. Se o feature map for constante (todas as partições degeneradas) ou a variância explicada da SVD for 0 → `ValueError`; nenhum dict é gravado.
5. Comprime por TruncatedSVD (mapa centralizado = PCA). Com poucas entidades o posto do mapa limita as componentes a n−1: os vetores são completados com colunas zero até IK_EMBEDDING_DIM (sempre `embedding_dim` elementos) e `svd_components_effective` fica no meta, com aviso.
6. Valida qualidade por cumvar e kNN overlap@10 com empates tratados (ver 6.2).
7. Salva dicts e meta consolidado.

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
| model_artifacts/ik_meta.json | JSON | qualidade, cobertura (linhas de train e test), psi_effective e svd_components_effective por tipo, contexto de execução |

Cada dict traz em `ik_meta`: `psi_config`, `psi_min`, `psi_effective`, `svd_components` (= embedding_dim), `svd_components_effective`, `svd_explained_variance`, `knn_overlap_at_10` (null quando indefinido) e `quality_ok`.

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

## 7. Regras de fallback

- Entidades com baixa frequência sao excluidas do treino do mapa IK.
- OOV_TOKEN recebe o centroide; AUTO_TOKEN recebe o centroide só quando não foi aprendido como área.
- Isso garante inferencia mesmo para categorias novas.
- Com menos de 2 entidades elegíveis de um tipo (ex.: uma única área) não há vizinhança a representar: todas recebem o vetor zero, com aviso (equivale a uma coluna constante nos modelos). Nenhuma conta elegível → `RuntimeError`.

## 8. Logging

- process_step: train_embedding_ik - pipeline completo.
- Avisos (partições degeneradas > 10%, colunas zero, qualidade abaixo do limiar): console + evento JSON `train_embedding_ik - aviso`.
- Em erro, inclui traceback no log e imprime a mensagem no stderr.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_train_embedding_ik.py | 38 | pipeline fim a fim; psi com piso/teto (30 e 591 entidades deixam de gerar embeddings constantes); mapa degenerado → ValueError sem gravar; dimensão declarada com colunas zero; overlap com empates; painel_test incluído; contrato mont_mi_z |
