# doc_helpers.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/helpers.py
- **Tipo:** Infraestrutura de logging e utilitários de execução de testes
- **Execução típica:** importado por scripts de pipeline e runners de teste

## 2. Objetivo

Centralizar a criação de loggers JSONL e o registro padronizado de eventos de execução, drift e testes no pipeline.

## 3. Funções disponíveis

| Função | Assinatura simplificada | O que faz | Usada em |
| --- | --- | --- | --- |
| get_general_logger | get_general_logger(executed_file=None, log_path=GENERAL_LOG_PATH) -> logging.Logger | Cria/recupera logger de execução geral (padrão pipeline_log.jsonl), criando a pasta de `log_path` e evitando handlers duplicados. `log_path` diferente do padrão usa um logger próprio (cada caminho grava no seu arquivo). `executed_file` não é usado (mantido porque os scripts chamam `get_general_logger(__file__)`; o arquivo de cada evento vai em `log_execution_event`). Grave só eventos JSON (`log_execution_event`); texto puro quebra o JSONL. | src/features.py, src/ingestion.py, src/outcome_reader.py, src/probability.py, src/analyze_ia.py, src/analyze_contamination.py, src/analyze_embedding.py, src/models/_*.py |
| get_drift_logger | get_drift_logger(log_path=DRIFT_MONITOR_LOG_PATH) -> logging.Logger | Cria/recupera logger específico de drift (padrão drift_monitor.jsonl; `log_path` respeitado como em get_general_logger). | src/models/_*.py (modelos com monitoramento de drift, ex.:_knn.py, _tcnautoencoder.py) |
| get_tests_logger | get_tests_logger(log_path=TESTS_LOG_PATH) -> logging.Logger | Cria/recupera logger de resumo de testes (padrão tests_log.jsonl; `log_path` respeitado como em get_general_logger). | tests/run_unit_tests.py, tests/run_smoke_tests.py, tests/run_end2end_tests.py, src/helpers.py (run_logged_unittest_main) |
| log_execution_event | log_execution_event(logger, executed_file, process_step, start_time, end_time, result, user=None) -> None | Serializa e grava um evento de execução em JSONL com usuário, timestamps, arquivo, etapa e resultado. | src/features.py, src/ingestion.py, src/outcome_reader.py, src/probability.py, src/analyze_ia.py, src/analyze_contamination.py, src/analyze_embedding.py, src/models/_*.py |
| log_drift_event | log_drift_event(logger, executed_file, model_name, stage, stats_all, stats_anomalies, extra=None, user=None) -> None | Serializa e grava estatísticas de drift por modelo/etapa em JSONL. | src/models/_*.py (modelos com análise de drift, ex.:_knn.py, _tcnautoencoder.py) |
| log_test_event | log_test_event(logger, executed_file, suite_name="unit_tests", tests_run, failures, errors, skipped=0, expected_failures=0, unexpected_successes=0, duration_seconds=None, extra=None, user=None) -> None | Grava resumo consolidado de execução de testes (unit/smoke/e2e) em JSONL, com metadados adicionais opcionais em extra. | tests/run_unit_tests.py, tests/run_smoke_tests.py, tests/run_end2end_tests.py, src/helpers.py (run_logged_unittest_main), tests/test_helpers.py |
| run_logged_unittest_main | run_logged_unittest_main(module_name="\\_\\_main\\_\\_", module_file=None, verbosity=2) -> None | Executa testes do módulo atual via unittest, registra resumo em tests_log.jsonl e encerra com código 0/1. | tests/test_*.py (chamada no bloco \\_\\_main\\_\\_), tests/test_helpers.py |
| _get_jsonl_logger / _logger_name | _get_jsonl_logger(name, log_path) -> logging.Logger | Funções internas: logger JSONL sem duplicar handlers; o nome inclui o caminho quando difere do padrão. | src/helpers.py |
| _format_dt | _format_dt(value) -> str | Função interna para normalizar datetime/string/None em texto para payload de log. | src/helpers.py (uso interno em log_execution_event) |
