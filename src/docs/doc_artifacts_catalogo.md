# doc_artifacts_catalogo.md

Última versão em: 29/03/2026

## 1. Objetivo

Mapear os artifacts existentes no projeto, com produtor, consumidor e status operacional no estado atual (as-is).

## 2. Escopo

- Pasta de outputs: `output/`
- Pasta de artifacts de modelo: `model_artifacts/`
- Referência de caminhos: `src/paths.py`

## 3. Outputs operacionais existentes

| Arquivo | Tipo | Gerado por | Consumido por |
| --- | --- | --- | --- |
| output/iqr.parquet e output/iqr.csv | output de anomalia | src/models/_iqr.py | outcome_reader.py, probability.py, analista |
| output/isoforest.parquet e output/isoforest.csv | output de anomalia | src/models/_isoforest.py | outcome_reader.py, probability.py, analista |
| output/eif.parquet e output/eif.csv | output de anomalia | src/models/_eif.py | outcome_reader.py, probability.py, analista |
| output/lof.parquet e output/lof.csv | output de anomalia | src/models/_lof.py | outcome_reader.py, probability.py, analista |
| output/knn.parquet e output/knn.csv | output de anomalia | src/models/_knn.py | outcome_reader.py, probability.py, analista |
| output/ecod.parquet e output/ecod.csv | output de anomalia | src/models/_ecod.py | outcome_reader.py, probability.py, analista |
| output/hbos.parquet e output/hbos.csv | output de anomalia | src/models/_hbos.py | outcome_reader.py, probability.py, analista |
| output/copod.parquet e output/copod.csv | output de anomalia | src/models/_copod.py | outcome_reader.py, probability.py, analista |
| output/fastabod.parquet e output/fastabod.csv | output de anomalia | src/models/_fastabod.py | outcome_reader.py, probability.py, analista |
| output/mcd.parquet e output/mcd.csv | output de anomalia | src/models/_mcd.py | outcome_reader.py, probability.py, analista |
| output/gmm.parquet e output/gmm.csv | output de anomalia | src/models/_gmm.py | outcome_reader.py, probability.py, analista |
| output/kdeadaptive.parquet e output/kdeadaptive.csv | output de anomalia | src/models/_kdeadaptive.py | outcome_reader.py, probability.py, analista |
| output/benfordregression.parquet e output/benfordregression.csv | output de anomalia | src/models/_benfordregression.py | outcome_reader.py, probability.py, analista |
| output/benford.parquet e output/benford.csv | output forense estrutural | src/models/_benford.py | analista |
| output/autoencoder.parquet e output/autoencoder.csv | output de anomalia | src/models/_autoencoder.py | outcome_reader.py, probability.py, analista |
| output/tcnautoencoder.parquet e output/tcnautoencoder.csv | output de anomalia | src/models/_tcnautoencoder.py | outcome_reader.py, probability.py, analista |

## 4. Artifacts existentes em model_artifacts

### 4.1 Model payload e meta

- autoencoder.pt, autoencoder_meta.json
- tcnautoencoder.pt, tcnautoencoder_meta.json
- isoforest.joblib, isoforest_meta.json
- eif.joblib, eif_meta.json
- lof.joblib, lof_meta.json
- knn.joblib, knn_meta.json
- ecod.joblib, ecod_meta.json
- hbos.joblib, hbos_meta.json
- copod.joblib, copod_meta.json
- fastabod.joblib, fastabod_meta.json
- mcd.joblib, mcd_meta.json
- gmm.joblib, gmm_meta.json
- kdeadaptive.joblib, kdeadaptive_meta.json
- benfordregression.joblib, benfordregression_meta.json

Observacao operacional (kdeadaptive): o payload joblib inclui threshold, threshold_global e thresholds_by_size; o meta inclui cortes/contagens por faixa e flags de estabilidade de threshold.

### 4.2 Artifacts transversais

- dict_iqr.json
- ruler.json
- result_benford.json
- output/benford_score.json
- dict_account_autoencoder.json
- dict_unit_autoencoder.json
- dict_account_ik.json
- dict_unit_ik.json
- ik_meta.json
- dict_account_tcnautoencoder.json
- dict_unit_tcnautoencoder.json

### 4.3 Arrays técnicos do TCN

- tcnautoencoder_train_dense.npy
- tcnautoencoder_train_scalar_dense.npy
- tcnautoencoder_train_account_idx.npy
- tcnautoencoder_train_unit_idx.npy
- tcnautoencoder_test_dense.npy
- tcnautoencoder_test_scalar_dense.npy
- tcnautoencoder_test_account_idx.npy
- tcnautoencoder_test_unit_idx.npy
- tcnautoencoder_score_dense.npy
- tcnautoencoder_score_scalar_dense.npy
- tcnautoencoder_score_account_idx.npy
- tcnautoencoder_score_unit_idx.npy

## 5. Status operacional (as-is)

- ACTIVE: outputs por modelo, payloads, meta, dict_iqr, ruler, result_benford, dicts IK, dicts TCN.
- TRANSITION: dicts AE ainda coexistem com IK (analyze_contamination usa AE; IF/EIF/LOF/kNN usam IK).
