# doc_config_gmm.md

Última versão em: 29/03/2026

## Configuração - GMM

### Contexto

Parametros do detector GMM (PyOD) para modelagem de densidade gaussiana multivariada e controle de convergencia EM.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| GMM_N_COMPONENTS | 1 | número de componentes | maior -> modelo mais flexivel | baseline atual e unimodal | PYOD DEVELOPERS. pyod.models.gmm.GMM. <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.gmm.GMM>. Acesso em: 15 mar. 2026. |
| GMM_COVARIANCE_TYPE | full | tipo de covariancia | altera complexidade e flexibilidade | full preserva correlação completa | scikit-learn GaussianMixture |
| GMM_TOL | 1e-3 | tolerancia de convergencia EM | menor -> mais iteracoes | equilibrio custo/precisão | scikit-learn GaussianMixture |
| GMM_REG_COVAR | 1e-6 | regularizacao da covariancia | maior -> mais estabilidade, menos fidelidade | evita singularidade | scikit-learn GaussianMixture |
| GMM_MAX_ITER | 100 | max de iteracoes EM | maior -> mais chance de convergencia | limite operacional | scikit-learn GaussianMixture |
| GMM_N_INIT | 1 | reinicializacoes | maior -> mais robustez, mais custo | baseline atual do projeto | scikit-learn GaussianMixture |
| GMM_CONTAMINATION | 0.0025 | taxa alvo inicial | maior -> mais atipicos | baseline de rodada | PYOD doc GMM |
| GMM_SCORE_BATCH_SIZE | 250000 | lote de score | maior -> maior memoria | throughput/memoria | Decisão de dominio |
| GMM_TRAINING_ROWS_CAP | 100000 | limite de treino | maior -> maior custo | cap operacional | Decisão de dominio |
| GMM_RANDOM_STATE | 117 | reproducibilidade | muda amostragem | auditoria | scikit-learn randomness |
| GMM_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de threshold | maior -> menos alertas | governança operacional | Decisão de dominio |

### Como modificar com segurança

1. Alteracoes de componentes/covariancia/tol/reg_covar/max_iter/n_init exigem retreino completo.
2. Alteracao de contamination segue fluxo analyze/set_contamination.
3. Reexecutar score apos mudancas de batch/cap.
