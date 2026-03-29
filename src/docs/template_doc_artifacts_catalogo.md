# template_doc_artifacts_catalogo.md

Última versão em: 29/03/2026

## Inventario produtor-consumidor e status operacional

---

## 1. Visao geral

Este catálogo mapeia os artefatos efetivamente presentes no workspace e seu papel no pipeline.

Legenda de status:

- **ACTIVE**: usado no runtime atual.
- **LEGACY-COMPAT**: mantido por compatibilidade, com substituto preferencial.
- **TRANSITION**: ativo, mas em migracao de padrão.

---

## 2. Outputs operacionais (pasta `output/`)

| Artefato | Tipo | Gerado por | Consumido por | Status |
| --- | --- | --- | --- | --- |
| `*.parquet` por modelo (ex.: `isoforest.parquet`) | Output de anomalia | `src/models/_*.py` | `ensembler.py`, análise técnica | ACTIVE |
| `*.csv` por modelo (ex.: `isoforest.csv`) | Output operacional BRL | `src/models/_*.py` | analista humano | ACTIVE |
| `analise_YYYYMM-YYYYMM.parquet/csv` | Consolidado final | `ensembler.py` | operação e investigacao | ACTIVE |

---

## 3. Model payloads e metadados (`model_artifacts/`)

| Artefato | Tipo | Gerado por | Consumido por | Status |
| --- | --- | --- | --- | --- |
| `*.joblib` (isoforest/eif/lof/knn/ecod/hbos/copod/fastabod/mcd/gmm/kdeadaptive/benfordregression) | modelo serializado | respectivos `src/models/_*.py` | re-score e reproduzibilidade | ACTIVE |
| `autoencoder.pt` | checkpoint torch | `src/models/_autoencoder.py` | score do autoencoder | ACTIVE |
| `tcnautoencoder.pt` | checkpoint torch | `src/models/_tcnautoencoder.py` | score do tcnautoencoder | ACTIVE |
| `*_meta.json` | metadados de treino/score | respectivos modelos | auditoria, drift, troubleshooting | ACTIVE |
| `ik_meta.json` | metadados do treino IK | `src/train_embedding_ik.py` | auditoria de embedding IK | ACTIVE |

---

## 4. Artefatos transversais

| Artefato | Papel | Principal produtor | Principais consumidores | Status |
| --- | --- | --- | --- | --- |
| `dict_iqr.json` | referência por grupo (avg/median/limites) | `src/features.py` | quase todos os modelos | ACTIVE |
| `ruler.json` | regua de padronizacao (mean/std) | `src/features.py` | `features.py` (score build) | ACTIVE |
| `dict_account_autoencoder.json` | embedding de conta (AE) | `src/models/_autoencoder.py` | `analyze_contamination.py` | TRANSITION |
| `dict_unit_autoencoder.json` | embedding de area (AE) | `src/models/_autoencoder.py` | `analyze_contamination.py` | TRANSITION |
| `dict_account_ik.json` | embedding IK de conta | `src/train_embedding_ik.py` | `isoforest/eif/lof/knn` | ACTIVE |
| `dict_unit_ik.json` | embedding IK de area | `src/train_embedding_ik.py` | `isoforest/eif/lof/knn` | ACTIVE |
| `dict_account_tcnautoencoder.json` | embedding de conta TCN | `src/models/_tcnautoencoder.py` | `tcnautoencoder` | ACTIVE |
| `dict_unit_tcnautoencoder.json` | embedding de area TCN | `src/models/_tcnautoencoder.py` | `tcnautoencoder` | ACTIVE |
| `result_benford.json` | resultado Benford classico | `src/models/_benford.py` | analista, rastreabilidade forense | ACTIVE |

---

## 5. Arrays NumPy técnicos

| Artefato | Papel | Gerado por | Status |
| --- | --- | --- | --- |
| `tcnautoencoder_train_dense.npy` e similares (`*_test_*`, `*_score_*`, `*_account_idx.npy`, `*_unit_idx.npy`) | cache/intermediario para pipeline TCN | `src/models/_tcnautoencoder.py` | ACTIVE |

---

## 6. Notas de transição relevantes

1. O pipeline de modelos IF/EIF/LOF/kNN ja usa dicts IK em runtime.
2. `analyze_contamination.py` ainda referência dicts de embedding AE para análise auxiliar.
3. A coexistencia AE + IK deve ser tratada como transição de ecossistema de embeddings, nao como duplicidade acidental.
