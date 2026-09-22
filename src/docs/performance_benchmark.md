# performance_benchmark.md

Última versão em: 29/03/2026

> Nota (2026-09-22): valores medidos ANTES das otimizacoes desta data (brute em LOF/kNN, ABOD/ECOD/COPOD/HBOS
> vetorizados, workers=0 e 4 threads nos autoencoders, paralelismo por lote). Alem disso, o log de 12-13/09/2026
> registra 25 h 25 min para `_tcnautoencoder.py` (nao 452 min) e 4-6 min para `ingestion.py`/`features.py`
> desde 26/03/2026. Recalcular apos a proxima execucao completa (`python src/run_pipeline.py full`).

Fonte: log/pipeline_log.jsonl
Gerado em: 2026-03-16 11:38:40

| nome | numero_etapas (número max de etapas) | tempo estimado (min) |
| --- | ---: | ---: |
| _autoencoder.py | 13 | 60.9 |
| _benford.py | 6 | 1.77 |
| _benfordregression.py | 10 | 4.25 |
| _copod.py | 9 | 2.2 |
| _ecod.py | 9 | 3.28 |
| _eif.py | 8 | 36.03 |
| _fastabod.py | 7 | 47.93 |
| _gmm.py | 7 | 2.02 |
| _hbos.py | 10 | 3.4 |
| _iqr.py | 6 | 0.75 |
| _isoforest.py | 9 | 3.4 |
| _kdeadaptive.py | 9 | 9.38 |
| _knn.py | 8 | 31.68 |
| _lof.py | 9 | 38.2 |
| _mcd.py | 7 | 1.62 |
| _tcnautoencoder.py | 13 | 452.5 |
| analyze_contamination.py | 21 | 91.2 |
| analyze_contamination_single.py | 9 | 63.53 |
| analyze_ia.py | 7 | 4.28 |
| features.py | 5 | 34.17 |
| ingestion.py | 2 | 49.98 |
| set_contamination.py | 5 | 5.1 |
| set_embedding.py | 1 | 0.02 |
