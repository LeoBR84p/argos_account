# doc_set_contamination.md

Última versão em: 25/09/2026

## 1. Identificação

- **Arquivo:** src/set_contamination.py
- **Tipo:** Aplicador controlado de contamination em config.py
- **Execução típica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo

Aplicar alteracoes de contamination de forma auditavel e validada, com backup e trilha de aprovacao.

Para o modelo KDEAdaptive, o aplicador tambem pode atualizar parametros opcionais de threshold por faixa de tamanho de grupo (n_train).

## 3. Regras de validação

1. decisions JSON deve conter _metadata.approved = true.
2. contamination_current de cada modelo deve bater com config.py atual.
3. contamination_new, quando informado, deve ser numero FINITO em [0.0001, 0.10]. NaN/Infinity (aceitos pelo json.load) sao rejeitados: `nan` no config.py resultante passava no ast.parse mas quebrava o import. contamination_current tambem precisa ser finito; `update_config_value_in_string` recusa valor nao finito.
4. analysis_file no metadata deve corresponder ao arquivo selecionado (comparacao com `os.path.normcase`: ignora maiusculas so onde o sistema de arquivos ignora).
5. Campos opcionais de KDEAdaptive, quando presentes, sao validados:
    - size_buckets_enabled_new: boolean
    - size_bucket_q1_new / size_bucket_q2_new: removidos (faixas do KDE agora por linhas da unidade, KDEADAPTIVE_UNIT_ROWS_BAND_EDGES); presentes -> erro
    - size_bucket_min_groups_new: inteiro >= 1
6. Erros de validacao e avisos sao impressos em stderr (`ERRO: ...`/`AVISO: ...`) e registrados como evento JSON (`set_contamination - validacao`) no pipeline_log; nada de texto puro no JSONL.

## 4. Entradas

| Entrada | Tipo | Função |
| --- | --- | --- |
| contamination_elbow_analysis_{timestamp}.json | JSON | referência técnica da análise |
| contamination_decisions*.json (em output/analyze/) | JSON | decisão aprovada do analista; o modo interativo lista so decisoes de contamination (nao as de embedding) |
| src/config.py | Python | alvo de alteracao |

## 5. Saídas e efeitos

| Saída | Conteúdo |
| --- | --- |
| alteracao em src/config.py | novos valores de contamination por modelo |
| backup config.py.bak_{timestamp} | rollback manual |
| audit/audit_{timestamp}.json | trilha completa: antes/depois, hashes e contexto (`config_before_sha256`/`config_after_sha256` com fins de linha normalizados, CRLF -> LF, pela mesma `convert_config2json.config_text_sha256` do `_meta.config_sha256` do config.json) |

Observacao: quando houver alteracao opcional de KDEAdaptive, o audit registra os campos em changes_applied[].extra_updates.

## 6. Modos de execução

- Interativo: escolha de arquivos e confirmacao no terminal.
- Programatico: função apply_contamination(..., dry_run=True/False).

## 7. Fluxo recomendado

1. Rodar analyze_contamination.py (le a distribuicao de referencia persistida no treino de cada modelo).
2. Revisar/editar decisions template.
3. Marcar approved=true.
4. Executar set_contamination.py em dry_run.
5. Executar set_contamination.py real.
6. Recalibrar os modelos alterados, sem retreino: `python src/run_pipeline.py models --recalibrate --models <lista>` (ou `python src/models/_<modelo>.py --recalibrate`). O limite e recalculado da distribuicao de referencia do artefato com a nova contamination; os size buckets do KDEAdaptive tambem sao lidos do config no `--recalibrate`.
7. Pontuar: `python src/run_pipeline.py models --score-only` (ou `full --from score`).

O audit (`audit_schema_version = 3`) registra `models_to_recalibrate` e `recalibrate_note` (antes `models_to_retrain`/`retrain_note`), e o resumo impresso mostra o comando de recalibracao.

## 8. Logging

- process_step: set_contamination - pipeline completo.
- Em erro, registra traceback no resultado.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_set_contamination.py | 6 | preservacao de comentarios, dry_run, backup/audit e validacoes de consistencia |
