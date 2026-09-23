# Revisão de código — 2026-09-22

Escopo: `src/` completo (15 modelos + pipeline). Referências no formato `arquivo:linha`.
Máquina alvo: AMD Ryzen 3 5400U (4 núcleos físicos / 8 threads), 16 GB, sem CUDA.
Baseline de testes antes de qualquer alteração: 632 passam, 10 falham (ver §5).

---

## 1. Score-only (inferência a partir de `model_artifacts/`)

### 1.1 Situação atual

- Nenhum modelo tem CLI (`argparse`); todo `main()` executa treino + score numa única passada e sobrescreve o artefato.
- `_iqr.py` **já é score-only**: não treina nada, só aplica `dict_iqr.json` ao `painel_score`.
- `analyze_contamination.py` já contém um "score-only" de fato para 12 modelos (carrega joblib, reconstrói matrizes e chama `decision_function`), mas com thresholds neutros e polaridade do LOF errada (§2.1).
- Threshold de decisão é **fixo do treino** em todos os modelos (`offset_`, `threshold_`, quantil de treino ou de validação persistido). Nada é recalculado a partir do `painel_score`. Score-only é, portanto, consistente com a execução completa.

### 1.2 O que falta em cada artefato para pontuar sem os painéis de treino

| Modelo | Não persistido hoje | Observação |
|---|---|---|
| isoforest, eif, lof, knn, ecod, hbos, copod, mcd, gmm, fastabod, kdeadaptive, benfordregression, autoencoder | `global_avg`, `global_median` (fallback final de `avg`/`median`) — calculados de `train_full` e descartados (ex.: `_isoforest.py:312-322`, `_lof.py:311-321`, `_knn.py:340-350`, `_ecod.py:289-295`, `_mcd.py:323-333`, `_kdeadaptive.py:279`, `_benfordregression.py:370-371`, `_autoencoder.py:322`) | Sem eles, o enriquecimento precisa reler `painel_train`/`painel_test` (só a coluna `mont_mi_w`) |
| tcnautoencoder | `global_avg`/`global_median` só no `tcnautoencoder_preproc_cache.json`, que é invalidado por `mtime` do `painel_score` (`_tcnautoencoder.py:415-423, 525`) | Mesmo fallback |
| eif | `threshold_degree` só no meta.json, não no joblib (`_eif.py:888-906`); classes `EIFTree`/`ExtendedIsolationForest` são serializadas sob `__main__` (`_eif.py:111, 226, 1001`) | `joblib.load` fora do próprio script exige o workaround de `analyze_contamination.py:949-960` |
| autoencoder, tcnautoencoder | background SHAP (200 janelas/linhas de treino) não persistido (`_autoencoder.py:332-344`, `_tcnautoencoder.py:875-889`) | Score-only precisa: persistir o background, reler o painel de treino, ou pular SHAP |
| ecod, copod | joblib carrega `U_l/U_r/U_skew/O` da última `decision_function` (centenas de MB inúteis) porque `_persist_model` roda depois do score (`_ecod.py:207-221`, `_copod.py:264-283`) | Deletar atributos antes do dump |
| benfordregression | `periods_map` gravado como `"conta\|area"` (`_benfordregression.py:1064`), mas `_build_regression_dataset` espera chave tupla (`:626, 648`) | Converter no load |
| todos | `FEATURE_ABS_CLIP`, hash dos dicionários IK / `dict_iqr` | Se `train_embedding_ik.py` for reexecutado entre treino e score, o modelo recebe vetores diferentes sem detecção |

### 1.3 Dependências fora dos modelos

- `features.py` sempre executa as 5 etapas e sobrescreve `ruler.json` e `dict_iqr.json` (`features.py:89, 400, 446`). Não há entrada para gerar só o `painel_score`. Um painel de score novo consistente com um modelo antigo exige rodar apenas `build_score` com o `ruler.json` da época do treino.
- ECOD e COPOD (pyod 2.0.7) recalculam a ECDF em `X_train ∪ X` a cada `decision_function`. O ECOD ainda pontua em lotes de 250k (`_ecod.py:442-448`), logo o score de uma linha depende do lote em que cai — o mesmo problema que `config.py:213-215` reconhece só para o COPOD. Score-only reproduz o comportamento atual, mas ele é instável por construção.

---

## 2. Erros, AI slop, stubs e matemática incorreta

### 2.1 CRÍTICO

| Arquivo | Achado |
|---|---|
| `analyze_contamination.py:1050-1053` | **Polaridade do LOF invertida.** `decision_function` do LOF (novelty) é "maior = inlier" (sklearn); só isoforest/eif são negados. O elbow do LOF foi calculado sobre a cauda dos inliers; `LOF_CONTAMINATION = 0.0352` (aplicado em 14/09, `audit/`) deriva dessa cauda. O módulo `_lof.py:536` usa `-score_samples`, correto. |
| `analyze_contamination.py:864` | Razão de percentis `s[p+1]/(|s[p]|+1e-10)` não é invariante a deslocamento e explode quando o score cruza zero. Para isoforest, `-decision_function = offset_ - score_samples` vale 0 exatamente no threshold vigente → o "salto" detectado é o próprio contamination atual (circular). GMM (−log p) também cruza zero. |
| `analyze_contamination.py:646-665` | Prefilter aplicado a kdeadaptive e benfordregression, que pontuam **por grupo** (média de −log densidade; frequências de dígitos). Selecionar ~27% das linhas mais anômalas segundo outros modelos vicia as estatísticas de grupo. |
| `_autoencoder.py:153-157, 695-697` | **Denoising não implementado.** `forward` devolve o próprio input (`return recon, scalar_x`); em `loss = criterion(recon, clean_target)`, `clean_target == noisy_scalar`. A rede reconstrói o input ruidoso. Correção: `criterion(recon, scalar_x)` com `scalar_x` limpo. |
| `_autoencoder.py:164-165, 826` e `_tcnautoencoder.py:1052-1068, 1426` | MSE não ponderada sobre features de escalas heterogêneas sem scaler: `dias_ultimo` em dias brutos (`features.py:237`, fill −1), `mont_mi_z` clipado só em ±1e6, demais em [−1,1]/{0,1}. O erro de reconstrução, o threshold e o gradiente são dominados por `dias_ultimo` e extremos de montante. Log do TCN: `p50=0.02, p99=220, max=5.9e7` vs threshold 1.71. |
| `_tcnautoencoder.py:1054` + `features.py:449-450, 492-493` | Montante vem de colunas diferentes: `mont_mi_wz` (winsorizado) em train/test e `mont_mi_z` (bruto) em score, tratados como a mesma feature. Mesma assimetria nos modelos que usam `mont_mi_z` com fallback `mont_mi_wz` (ex.: `_isoforest.py:446`). |
| `_eif.py:105-108` | `c(2) = 2(ln 1 + γ) − 1 ≈ 0.154`; a convenção de Liu et al. e do sklearn é `c(2) = 1`. Folhas de 2 pontos (comuns com `max_samples=256`, `max_depth=8`) recebem caminho ~0.85 menor → grau inflado sistematicamente. |
| `_fastabod.py:424-427, 445-447, 463-465` + pyod `abod.py:82-83` | Pares com vizinho idêntico ao ponto são descartados; com ≥9 vizinhos idênticos `np.var([]) = nan` (warnings **suprimidos** pelo código); com 1 par válido o score é `-0.0`, o máximo possível. Qualquer NaN em `decision_scores_` → `threshold_ = nan` → `atipico = 0` para todas as linhas e meta.json com `NaN`. Não há `np.isfinite(threshold)`. Colunas discretas (`tipo_doc_hot`, `e_primeiro`, `sin/cos_data`) tornam duplicatas exatas plausíveis. |
| `_benfordregression.py:288, 613, 861` | Thresholds calibrados em grupos com `n ≥ 30` aplicados no score a grupos com `n ≥ 1` (`min_lancamentos=0`). Grupos pequenos têm frequência quase one-hot → MAD ≈ 0.15-0.2 por ruído amostral, propagado a todos os lançamentos do grupo. |
| `_benfordregression.py:156-175, 697-702` | Seleção Ridge vs RF por R² em `X_test`, mas `test_df` está dentro de `train_full` → RF (200 árvores) vence por memorização, não por generalização. |
| `train_embedding_ik.py:539, 575` | `"psi": int(IK_PSI)` com `IK_PSI = 0.0025` grava `0`; o `psi_eff` real (`:120`) não é persistido. |
| `train_embedding_ik.py:531` | `"AUTO"` é entidade legítima com perfil próprio (`features.py:315`), mas `category_to_vector[AUTO_TOKEN] = centroid_list` sobrescreve o vetor aprendido. |
| `analyze_embedding.py:305` | `psi_int = max(1, int(round(0.0025))) = 1` → `hi == lo` em todas as partições → feature map constante → toda a análise de `IK_EMBEDDING_DIM` é ruído. O treino usa `_resolve_psi` (fração de n); análise e treino avaliam mapas diferentes. |
| `set_embedding.py:29` e `set_contamination.py:30` | `ANALYSIS_DIR = SRC_DIR/"analyze"`, mas os analisadores gravam em `paths.ANALYZE_DIR = output/analyze` (`paths.py:18`). Modo interativo nunca encontra os arquivos. README passos 4 e 10 citam `src/analyze/`. |
| `probability.py:21, 285-298` + `src/config.json` | `probability.py` lê `config.json` gerado em 28/03 (todos os `contamination = 0.009`); `set_contamination.py` reescreve `config.py` (14/09) mas nunca chama `convert_config2json.py`. Wi, `C_real` e `P(FP|Alerta)` usam valores obsoletos. |
| `probability.py:141-145` | `Wi = min(1, pct_k2 / unique_no_doc_pct)` é razão de duas taxas marginais sem termo de interseção: um modelo cujos alertas estão todos fora do consenso recebe `w = 1`. `outcome_reader.py:326-345` calcula outro "Wi" (docs totalmente atípicos). |
| `probability.py:316-333` | `k = ceil(log(E/φ) / log(P̄err))` assume independência entre modelos (violada: mesmas 7 features) e aumentar φ **aumenta** k, contrário ao significado declarado no README. Incompatível com `outcome_reader.py:374` (`ScoreR ≤ φ = 25%`, logo "99% de certeza" é inatingível). README l.106 define "Peso em K" como P(falhar em encontrar); código e `doc_probability` §4.6-4.7 o usam como P(FP). |
| `_tcnautoencoder.py:750-752, 763` | `groupby(observed=False)` com chaves categóricas conta grupos vazios do produto cartesiano: log reporta 12.883 grupos excluídos para 5.427 linhas sem janela. |
| `_tcnautoencoder.py:595-604, 1341-1344, 936-940` | Linhas não-JSON (banners, `Epoch …`, `CSV salvo`) gravadas em `pipeline_log.jsonl` (confirmado no log). |

### 2.2 MÉDIO (transversal aos modelos)

- **`MODELS_DIR.mkdir` no diretório errado** em 14 módulos (ex.: `_isoforest.py:665`, `_lof.py:685`, `_ecod.py:563`, `_kdeadaptive.py:1029`, `_benford.py:238`, `_autoencoder.py:945, 1025`): cria `src/models/` (código-fonte) enquanto os artefatos vão para `MODEL_ARTIFACTS_DIR`. Só não falha porque `dict_iqr.json` já obriga a existência da pasta. Os testes mascaram ao patchar `MODELS_DIR` junto com `MODEL_PATH`.
- **`painel_test` não é hold-out**: `train_full = concat(train, test)` alimenta o fit, e depois `test_df` "calibra" `threshold_test_calibrated` / `threshold_stability_warning` (ex.: `_knn.py:148-150, 186`, `_hbos.py:139-141, 193`, `_copod.py:144-146`, `_kdeadaptive.py:149, 202-216`, `_mcd.py:127, 164`). Métricas in-sample rotuladas como validação. `features.py:399-400` ainda calcula `dict_iqr` antes do split, incluindo linhas do teste. Split é aleatório estratificado (`features.py:403-437`), não temporal.
- **`anomaly_rate_test` tautológica** (`_knn.py:540-542`): threshold é o quantil `1−c` dos mesmos scores.
- **Coluna base inconsistente**: `_prepare_reference_keys` prefere `mont_mi`; `_build_global_reference_stats` prefere `mont_mi_w` (ex.: `_isoforest.py:304` vs `:650`). Fallback global em escala diferente da coluna de saída.
- **`training_rows_fit = min(total, CAP)`** em vez do tamanho medido (ex.: `_isoforest.py:732`, `_lof.py:763`); grava 0 quando `CAP ≤ 0`.
- **Texto empírico hard-coded no meta**: `"Correlacao Spearman com IF: ~0.83"` (`_eif.py:968`), `"kNN vs LOF: ~0.96"` (`_knn.py:763`), `N_JOBS_REGULATORY_RATIONALE` (`_copod.py:76-79`), `"Erro esperado de 16-100% em dados sintéticos"` (`analyze_contamination.py:1262`), `bandwidth_strategy: "... alpha_0.5"` fixo (`_kdeadaptive.py:1095`). Nada disso é calculado.
- **`n_jobs_effective` sempre −1** (`_copod.py:178`): pyod só altera `self.n_jobs` quando `n_features ≤ n_jobs`.
- **GMM com `n_components=1`** é uma única gaussiana → −log p = ½·Mahalanobis clássico + const, redundante com o MCD (versão robusta). Meta afirma "captura multimodalidade" (`_gmm.py:685`). Guarda `threshold > 0` (`_gmm.py:195, 683`) é falsa: −log p é negativo quando p(x) > 1, plausível em 7-D com binárias.
- **`config.py:142`** comentário invertido: `support_fraction` maior ⇒ ponto de ruptura **menor**.
- **MCD/GMM/FABOD em float32** (`validate_data` preserva dtype): FAST-MCD, `pinvh`, EM e a variância de wcos (com `|a−p|²·|b−p|²` até 1e24) rodam em float32.
- **HBOS `_extract_bin_counts`** (`_hbos.py:507-518`) assume `hist_` lista; no modo `fallback_int` o pyod cria array 2-D e `n_bins_effective` fica errado. `HBOS_MIN/MAX_BINS` só geram flag no meta, nunca limitam (`:174-178`).
- **KDE**: threshold in-sample com auto-inclusão do kernel (`_kdeadaptive.py:171`); score de grupo é média de NLL sem guarda por tamanho do grupo de score (`:573`); linhas sem feature válida pontuadas com vetor zero (`:413, 685, 721`); buckets de tamanho comprimidos pelo cap 200 (`:815-831`).
- **BenfordRegression**: doc diz `max(mad_1d, mad_2d)`, código usa média (`_benfordregression.py:909`); encoders ordinais em Ridge (`:494-496, 681`); `log_n_lancamentos` mensal no treino vs painel inteiro no score (`:590-594`).
- **Benford**: denominador inclui zeros (`_benford.py:63, 87, 151`; grupo só de zeros → MAD = 1/9 → "Atípico"); sem `n` mínimo por grupo; extração de dígitos por `str(float)` erra para `|x| < 1` (0.47→46, 0.57→56 …; `:331-333, 344-346`).
- **IQR**: quartis sobre `mont_mi_w` (winsorizado) aplicados a `mont_mi` bruto (`features.py:158-161` vs `_iqr.py:65, 150`) — sinal pode divergir e cair em `no_match` silencioso (`_iqr.py:227-230`, `NaN > x = False`); grupos com `n=1` têm `iqr=0` e flagam tudo; `n` não é persistido.
- **Autoencoder**: OOV de conta nunca treinado (`_autoencoder.py:471, 446`: NaN vira token `"nan"`, linha 0 fica com init N(0,1)); `scheduler_patience=7` vs `early_stopping=10` deixa ≤2 épocas com LR reduzido; `noise_resample_each_epoch` é liga/desliga do ruído (`:694`); `except Exception` engole checkpoint corrompido (`:666-673`); batches com loss não finita descartados em silêncio (`:702-703`; TCN `:1302-1303`).
- **TCN**: `bottleneck_time=5` a partir de 4 passos **expande** (`:237`); padding simétrico — não é TCN causal como a doc diz (`:138`); `kernel_size` só funciona com 3 (`padding=1` fixo em `:202-213`); `except Exception` no resume deixa pesos do checkpoint com otimizador zerado (`:1272-1279`).
- **features.py**: `groupby(observed=False).apply` em chave categórica chama a função em milhares de grupos vazios (`:266-269`); `_filter_and_save` morto (`:278-295`).
- **train_embedding_ik.py**: feature map é 1 bit axis-aligned por estimador (`:357-378`), não o Isolation Kernel canônico (Voronoi ψ-célula) que a doc promete; `TruncatedSVD` sem centralização gasta 1 dimensão com o offset (`:400-409`).
- **analyze_contamination**: `compute_elbow_candidates` nunca devolve `None` (fallback com ×0.75/1.00/1.25 arbitrários, `:891`) e o template ignora `fallback_used` (`:1339-1355`); MAD sem piso → viés para 95% ("near cap" do README); `_save_analysis_json` ignora `timestamp` (`:1310`) → `analysis_sha256` do audit pode ser de outra execução; "threshold atual" do histograma é quantil, não o threshold do payload (`:1412`).
- **set_contamination**: `PROJ_DIR.glob("**/*decisions*.json")` varre `.venv`/`output` (`:595`); `dry_run` hard-coded `False` (`:344, 385, 611`) embora a doc descreva `dry_run=True`.
- **config.py:70-71**: comentário "4 de 15 votantes" com `ENSEMBLER_MIN_MODELS = 14`; `tests/test_config.py` espera 4 (6 testes falham). `outcome_reader.py` com `--k` default 14 exporta docs com ≥14 votantes → ScoreR quase constante.

### 2.3 AI slop / duplicação / testes

- **18 funções idênticas ou quase** replicadas em 13-15 módulos (`_read_panel`, `_validate_required_columns`, `_normalize_category`, `_prepare_reference_keys`, `_collect_training_metadata`, `_downsample_training_frame`, `_to_float32_feature`, `_prepare_scalar_matrix`/`_prepare_model_matrix`, `_extract_embedding_matrix`, `_load_embedding_dictionary`, `_compute_degree_stats`, `_load_iqr_dictionary`, `_enrich_with_reference_stats`, `_build_global_reference_stats`, `_save_outputs`, `_save_parquet`, `_save_csv_brl`, `_format_brl_number`) e mais 6 entre AE/TCN. Já divergiram (`np.vstack` vs `np.asarray`, in-place vs `copy()`, `compress="lz4"` vs `("lz4", 3)`, tabs vs espaços). `analyze_contamination.py:693-829` duplica tudo de novo.
- **Código morto**: `_compute_thresholds_by_size` e `_format_brl_number` no KDE (`_kdeadaptive.py:844, 1149`); `score_samples` do EIF (`_eif.py:271-272`); `try/except TypeError` para `n_jobs`/`n_bins` que nunca dispara (`_ecod.py:428-432`, `_hbos.py:479-483`); fallback `scale == 0` no LOF (`_lof.py:487-489`); `regexp` registrada e nunca usada (`ingestion.py:103-112`, `general_ledger.py:79-87`); `_compute_elbow_candidates_with_fallback` (`analyze_contamination_single.py:116-156`); `threshold_combined: 1.0` nunca lido (`_benfordregression.py:1060`); `fill_values` persistidos e nunca lidos (todos).
- **Testes que não testam o módulo**: `test_knn.py:113-127, 157-164`, `test_mcd.py:76-87, 132-139`, `test_gmm.py:150-159` (`zero_guard = 0.0 if 0.0 > 0 else 0.0`), `test_fastabod.py:79-83, 133-140` reimplementam a fórmula inline. `test_eif.py:270-337` mocka até a classe do modelo. Nenhum round-trip joblib → score em modelo algum.
- **`if __name__ == "__main__"` no meio do arquivo** deixa classes fora quando rodado como script: `test_iqr.py:70`, `test_ecod.py:193`, `test_train_embedding_ik.py:88`, `test_set_embedding.py:151`, `test_probability.py:139`, `test_outcome_reader.py:88`.
- **Docs**: todas as `doc_model_*.md` citam Ryzen 5 5600U, contagens de teste antigas (ex.: "7 testes" com 21), `contamination 0,25%` com valores atuais bem diferentes, `random_state` 83/89 com `RANDOM_SEED = 67`. `performance_benchmark.md` está desatualizado: o log mostra ingestion 4-6 min (não 50) e features 4-6 min (não 34) desde 26/03, e TCN **25 h 25 min** (não 452 min) em 12-13/09.

---

## 3. Otimização (CPU 4C/8T, 16 GB, sem CUDA)

### 3.1 Onde está o tempo (medido em `log/pipeline_log.jsonl`)

| Etapa | Medido | Causa raiz |
|---|---|---|
| `_tcnautoencoder.py` | 25h25 (12-13/09), 97% em 17 épocas × 87 min | 8 threads intra-op + 4-8 workers de DataLoader em 4 núcleos; épocas 12-17 sem ganho (`patience=6`); validação completa (4M janelas) a cada época; SHAP 37 min |
| `analyze_contamination.py` | 65 min, **LOF = 84%** (3.291 s para 250k linhas) | `ball_tree` em 27 dimensões (sklearn escolheria `brute`/ArgKmin para d > 15); cap de treino 1M; chamada única de 250k |
| `_fastabod.py` | 47 min | `_decision_function_fast` do pyod é loop Python por ponto (45 pares, 90 `array_equal`, `np.var` de lista); proporcional a linhas de test+score, **não** ao cap de 20k |
| `_lof.py`, `_knn.py`, `_eif.py` | 38 / 32 / 36 min | idem LOF; EIF: loop Python sobre 200 árvores com `einsum` float64 em 1M linhas de uma vez (`_eif.py:206-211, 368`) |
| `_autoencoder.py` | 61 min | `num_workers=4` com `TensorDataset` em memória (8 processos por época, `__getitem__` escalar); sem `set_num_threads` |
| `_kdeadaptive.py` | 9 min | fallback global pontuado grupo a grupo contra 10k pontos; `pd.to_datetime` do painel inteiro por grupo (`:430-431`) |
| `features.py` / `ingestion.py` | 4-6 min cada (não 34/50) | `read_table` sem seleção de colunas; 4 `merge` por `id`; `apply` por grupo na etapa 3; COUNT + `ORDER BY` + `date()` por linha no SQLite |

### 3.2 Vetorização (loops Python por linha/grupo)

1. **Embeddings** (todos os modelos IK): `series.map(lambda)` + `.map(dict)` + `np.vstack([... for v in ...])` por chunk (`_isoforest.py:421-431`, `_lof.py:408-418`, `_knn.py:424-433`, `_eif.py:636-645`). Substituir por matriz `(n_cat, dim)` float32 + `pd.Index.get_indexer` + fancy indexing (padrão já existe em `analyze_contamination.py:765-784`).
2. **`_normalize_category` via `.map(lambda)`** e `sign` via `.apply` por linha (todos; `_iqr.py:150`, `features.py:158`): `astype("string").str.strip()` + máscara.
3. **`_prepare_model_matrix`/`_prepare_scalar_matrix` por chunk** refaz `to_numeric`/`nan_to_num`/`clip`: montar a matriz do score uma vez (1M × 27 float32 = 108 MB) e fatiar. `np.nan_to_num` sem `copy=False` copia a matriz inteira.
4. **Enriquecimento antes do filtro**: dois `merge` sobre todo o painel e só depois `atipico == 1` (~1-3% das linhas). Inverter a ordem.
5. **FastABOD**: reimplementar o score em NumPy com a semântica do pyod (ddof=0, descarte de pares com norma zero, ×−1) via `einsum` por lote de 50k (`G` = 40 MB) — de 47 min para segundos; usar a mesma função no fit para o percentil ficar coerente.
6. **ECOD/COPOD**: ECDF só de treino via `np.searchsorted` em colunas ordenadas persistidas (7 × 1M float32 = 28 MB), `skew_sign` fixado no treino, piso `1/(n+1)`. Elimina a dependência do lote/painel, remove `X_train` do artefato e mantém `threshold_` válido.
7. **HBOS**: `_calculate_outlier_scores_auto` do pyod é loop Python por amostra; regra reproduzível com `np.digitize` + `np.where` (identidade verificável contra `decision_function`).
8. **KDE**: pontuar todos os grupos em fallback numa única chamada de `_score_adaptive_kde` e agregar por `np.bincount`; usar `groupby(...).indices` em vez de materializar sub-DataFrames (`:613, 677, 713`); pré-computar `months_code`/`sign_code` fora do laço (`:430-431`).
9. **BenfordRegression/Benford**: `_extract_digits` com `Decimal` chamado 2× por valor por grupo (`_benfordregression.py:532-555, 609-610`) e 3 `.apply` por linha sobre o ledger (`_benford.py:64-66`). Extrair dígitos uma vez para o painel inteiro (numpy) e usar `np.bincount(group_id*9 + d1−1)`; substituir os dois loops por `crosstab`.
10. **`_downsample_training_frame`**: `train_full.copy()` + loop `groupby → sample` → permutação única + `cumcount() < quota`.
11. **features.py**: `columns=[...]` no `read_table` (`:122-125`); normalizar `area_depto` uma vez; trocar 4 `merge` por alinhamento de índice (`:389-390, 485-486`); `groupby.rolling("92D")` Cython em vez de `apply` (`:250-269`); `observed=True`; `pq.read_metadata().num_rows` para contagens.
12. **TCN**: `_build_sliding_windows` materializa 4 colunas em listas Python (`.tolist()`, `:1084-1088`, 62-82 s); `torch.as_tensor(scalar_sorted).unfold(0, 24, 1)` gera janelas já em layout `(C, T)` sem o `transpose` (`:231`).
13. **outcome_reader**: laço O(docs × modelos) com `Series.get` (`:359-368`) → `R = φ·(1 − exp(FA @ log(1−w)))`; `.apply(_canonical_doc_number)` em 918k linhas (`:249`).

### 3.3 Paralelismo e threads — recomendação para o 5400U

Princípio: **4 workers = núcleos físicos**. SMT rende pouco em GEMM/argsort/conv (unidades FP compartilhadas) e dobra a memória residente de workers loky (~200-300 MB cada com numpy/pandas/sklearn importados). Regra: `threads_intra_op + workers_de_processo ≤ 4`.

| Componente | Hoje | Recomendação |
|---|---|---|
| `ISOFOR_N_JOBS`, `KNN_N_JOBS`, `FABOD_N_JOBS`, `LOF_N_JOBS`, `ECOD_N_JOBS`, `COPOD_N_JOBS` | −1 (= 8) | **4**. `n_jobs=-1` com ball_tree usa `Parallel(prefer="threads")` (sem BLAS, sem oversubscription, mas 8 threads em 4 núcleos rende pouco). ECOD/COPOD abrem **7 processos loky** (um por feature) para 7 `argsort` memory-bound em 4 núcleos, com `verbose=True` hard-coded no pyod poluindo o stderr. |
| `LOF_ALGORITHM`, `KNN_ALGORITHM` | ball_tree | **Aplicado: `brute`** (benchmark sintético 200k×27, 4 threads, resultados idênticos: LOF fit 1115 s → 36 s, score 50k 341 s → 9,7 s; kNN fit+query 50k 343 s → 21 s). Justificativa original: `brute` (ArgKmin OpenMP, chunked, sem matriz N×N) para d = 27; a heurística do próprio sklearn escolhe brute quando `n_features > 15`. Com brute o paralelismo é OpenMP: `OMP_NUM_THREADS=4` e **não** empilhar `joblib.Parallel` por chunk. Exige refit. |
| `LOF_TRAINING_ROWS_CAP` | 1.000.000 | É o driver de custo (KNN com 200k gasta 1/10). Decisão de modelagem; exige refit. |
| Workers de processo para LOF/KNN | — | **Não usar**: cada processo desserializa `_fit_X` (1M × 27) + árvore + distâncias ≈ 400 MB; threads nogil já ocupam os núcleos. |
| `torch.set_num_threads` (AE) | ausente (default 8) | **4** + `set_num_interop_threads(1)`; `OMP_NUM_THREADS=4`. |
| `_configure_torch_threads` (TCN, `:530-543`) | `os.cpu_count()` = 8 intra + 8 interop | **4 intra, 1 interop**. |
| `train_num_workers` (AE e TCN, `config.py:254, 294`) | 4 (+ `persistent_workers` no TCN: 8 processos vivos) | **0**. `TensorDataset`/gather numpy residente em RAM (TCN: 447 MB + 2 × 128 MB cabe em 16 GB) custa ms por batch; workers só valem para I/O/decodificação. No Windows (`spawn`, confirmado pelos caminhos no log) cada worker reimporta torch/pandas/shap. Alternativa mínima: `BatchSampler` com `batch_size=None` para indexar o tensor de uma vez. |
| TCN treino | `patience=6`, validação completa por época, `score_batch_size=32768` | `patience=3` (poupa ~4,4 h na execução observada); validação por época em subconjunto fixo (~500k janelas) e completa só para o quantil final; testar 4-8k no score (ativações de 201 MB por tensor com 32k). |
| EIF score (`decision_function`) | loop Python sobre 200 árvores, 1M linhas de uma vez | `joblib.Parallel(n_jobs=4, prefer="threads")` sobre árvores (fancy indexing/ufuncs liberam o GIL); fatiar em `EIF_SCORE_BATCH_SIZE` também no threshold/calibração (`:368, 730-731`); manter `normals` em float64 no fit para evitar o cast de `X` por passo. |
| KDE por grupo | sequencial | `joblib.Parallel(n_jobs=4, backend="loky")` sobre lotes de grupos balanceados por `n_g × n_train_g`, com `threadpool_limits(1)` no worker (senão 4 × 8 threads BLAS). Fallback global em chamada única com BLAS livre. |
| FastABOD (se mantiver o pyod) | sequencial | `joblib.Parallel(n_jobs=4, loky)` sobre lotes de 250k (`decision_function` é Python puro → speedup ~linear), `n_jobs=1` no `NearestNeighbors` dentro do worker. ~47 → ~12 min; a vetorização (§3.2 item 5) é muito superior. |
| `ANALYZE_CONTAMINATION_PARALLEL_WORKERS` | 2 (grupos A/B/C com caps 3/1/2) | **1**: LOF sozinho ocupa as 8 threads e é 84% do tempo; tudo o mais sobreposto soma < 1 min. Se mantiver 2, `threadpool_limits(4)` em cada `decision_function`. `ThreadPoolExecutor` é a escolha certa (sklearn/pyod liberam o GIL); `ProcessPool` copiaria matrizes e payloads. |
| features.py etapa 3 | sequencial | Única etapa limpa para `joblib.Parallel(n_jobs=4)` por partição de `area_depto` (≈0,25 GB/partição); ganho máximo ~60 s — priorizar os itens vetoriais. |
| BLAS (MCD/GMM/KDE) | default (8 threads OpenBLAS) | `threadpoolctl.threadpool_limits(4)`; envolver o fit do EIF em `threadpool_limits(1)` (matrizes ≤ 256 × 27). |

Memória: nenhum componente chega perto de 16 GB com 4 workers (pior caso estimado: 4 processos loky do KDE ≈ 1,2 GB + processo principal com `train_full` + `score_df`). O limitante é CPU, não RAM.

---

## 4. Status das correções (2026-09-22, branch `claude/nifty-pasteur-af6qkw`)

Aplicado (com testes de equivalência numérica contra a implementação anterior onde a mudança era só de otimização):

- **Score-only** nos 15 modelos (`--score-only`), artefatos com `score_only_schema_version`, `global_avg/median`, threshold, background SHAP e scaler; `features.py --score-only`; teste de ida e volta `tests/test_score_only_roundtrip.py`.
- **Orquestrador** `src/run_pipeline.py` (modelos em paralelo N×T threads, pipeline completo, logs por script).
- **Config**: `N_JOBS` por processo (`CONTABIL_N_JOBS`, default 4), `brute` em LOF/kNN/FABOD (benchmark §3.3), `workers=0` + 4 threads nos autoencoders, TCN `patience=3` + validação em subconjunto, `standardize_features`, `BENFORD_MIN_N`.
- **Matemática**: alvo limpo no denoising do AE; padronização por feature em AE/TCN; `c(2)=1` no EIF; ABOD vetorizado com dedup e threshold finito; ECOD/COPOD com ECDF só do treino (`EcdfOutlierScorer`, consistente por lote); HBOS vetorizado idêntico ao pyod; polaridade do LOF e métrica de elbow invariante a deslocamento em `analyze_contamination`; prefilter fora de kde/benford; `min_lancamentos` no score do BenfordRegression e one-hot no Ridge; Benford sem zeros no denominador e `n` mínimo; `psi_effective` e `AUTO` preservado no IK; SVD centralizada; `analyze_embedding` reusa o treino (psi correto); `Wi` com interseção compartilhado entre `probability` e `outcome_reader`; `config.json` regenerado com sha.
- **Código/slop**: `MODEL_ARTIFACTS_DIR.mkdir`, classes picláveis fora de `__main__` (`_eif_core`, `_scoring_core`, `_abod_core`), textos fabricados removidos, código morto removido, `allow_nan=False` nos metas, log só JSON no TCN, prompt do TCN não interativo, `ANALYZE_DIR` correto em `set_*`, README.
- **Otimização**: embeddings por `get_indexer`, matriz de score única por lote, filtro antes do enriquecimento, downsample sem cópia (mesmas linhas), `threadpool_limits`, score paralelo por lotes (IsoForest/EIF), KDE por `groupby.indices` + fallback global em chamada única + `joblib` por grupos, dígitos vetorizados, `features.py` com leitura por colunas/merges por índice/rolling Cython, ingestion sem COUNT/ORDER BY.

Aplicado na segunda rodada:

- Split temporal (`TEST_HOLDOUT_MONTHS = 3`) e diagnósticos fora da amostra (`HOLDOUT_DIAGNOSTICS`, modelo auxiliar só no painel_train) em copod, hbos, mcd, gmm, fastabod, knn, eif, kdeadaptive e benfordregression; seleção Ridge vs RF fora da amostra.
- GMM com `n_components` por BIC; com k = 1 sai da votação em `outcome_reader`/`probability`.
- `scheduler_patience = 3` no AE; CSV vazio não quebra mais `_format_brl_series`.

Aplicado na quarta rodada (verificação geral, 2026-09-23):

- **Features/ingestão**: mesma coluna `mont_mi_z` bruta (régua winsorizada do painel_train) no treino e no score; winsorização só no painel_train; `log1p_var_median_3m = sign(r)·log1p(|r|)`, `r = (V−M)/|M|`, mediana 3m só do passado; `dict_iqr` sobre `mont_mi` bruto com `n`; ordenação determinística; sin/cos com ano bissexto.
- **Embeddings IK**: `psi` efetivo com mínimo `IK_PSI_MIN` (fim dos embeddings nulos), sha256 dos dicionários validado no score-only e em `analyze_contamination`.
- **Modelos escalares**: MCD/GMM só com features contínuas; FastABOD, kNN, LOF e EIF com `StandardScaler` persistido; IQR com `IQR_MIN_GROUP_N` também no nível 1d; diagnóstico fora da amostra em ECOD, IsoForest e LOF; testes com pyod real.
- **Benford**: limites Nigrini corretos no teste de dois dígitos; BenfordRegression com dígitos brutos e thresholds K-fold.
- **KDE**: threshold de decisão calibrado no painel_test por (grupo, janela do período de score) com auxiliar só do painel_train (taxa em painel novo ≈ contamination; antes ~0,40); fallback LOO registrado em `threshold_source`.
- **Autoencoders**: TCN atribui o erro à linha da própria posição; checkpoint retomado só com impressão digital idêntica; embedding OOV treinado.
- **Consolidação**: `analyze_contamination` com dicionários IK, scalers e colunas ativas por modelo, cotovelo por proeminência do log(delta); `analyze_ia` lê `score_r_pct` numérico; `outcome_reader` por (emp, no_doc); `run_pipeline` com resumo sempre gravado; proxy sem senha em shell/`setx`; testes isolados de `log/` e com pyod real fixado no conftest.
- Todos os artefatos mudaram de schema: exige `features.py` + retreino completo.

Aplicado na quinta rodada (treino apartado do score, 2026-09-23):

- `mont_mi_z` fora da reescala em kNN/LOF/EIF/FastABOD (já na régua winsorizada); AE/TCN com `sign(z)·log1p(|z|)` no montante.
- KDE com unidade fixa (conta, área, mês) na calibração e no score; treino não lê START_SCORE/END_SCORE.
- `--train-only` em todos os modelos, Benford e `run_pipeline`: o treino não lê o painel_score nem grava dados dele no meta; cache do TCN independente do painel_score.
- Benford: referência só de START_TRAIN..END_TRAIN; score comparado a ela (`output/benford_score.json`).
- `analyze_contamination` escolhe a contamination nos dados de ajuste (painel_train + painel_test), amostra determinística por unidade; nunca lê o painel_score.
- Limitação conhecida: no KDE, o cotovelo de contamination nos dados de ajuste é aproximado (autoinclusão do kernel).

Pendente:

- Modelo probabilístico de `k`/φ em `probability.py`: aguarda definição de φ e dados de revisão humana.
- Retreino completo e nova análise de contamination (em especial `LOF_CONTAMINATION`) nos dados reais.

## 5. Baseline de testes (antes de qualquer alteração)

`pytest tests -q --no-cov`: **632 passed, 10 failed**.

- `test_config.py` (6): `assertEqual(config.ENSEMBLER_MIN_MODELS, 4)` com valor 14.
- `test_analyze_contamination.py` (2): `_load_or_build_precomputed_matrices` faz `stat()` em `input/processed/painel_score.parquet` (arquivo real ausente).
- `test_models_main_happy_paths.py::test_tcn_main_happy_path` (1) e `test_set_contamination.py::test_main_returns_code_and_logs` (1).
