# doc_set_contamination.md

## 1. Identificacao
- **Arquivo:** set_contamination.py
- **Tipo:** Aplicador controlado de contamination em config.py
- **Execucao tipica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo
Aplicar alteracoes de contamination de forma auditavel e validada, com backup e trilha de aprovacao.

## 3. Regras de validacao
1. decisions JSON deve conter _metadata.approved = true.
2. contamination_current de cada modelo deve bater com config.py atual.
3. contamination_new, quando informado, deve estar em [0.0001, 0.10].
4. analysis_file no metadata deve corresponder ao arquivo selecionado.

## 4. Entradas

| Entrada | Tipo | Funcao |
|---|---|---|
| contamination_elbow_analysis.json | JSON | referencia tecnica da analise |
| contamination_decisions_template_*.json | JSON | decisao aprovada do analista |
| src/config.py | Python | alvo de alteracao |

## 5. Saidas e efeitos

| Saida | Conteudo |
|---|---|
| alteracao em src/config.py | novos valores de contamination por modelo |
| backup config.py.bak_<timestamp> | rollback manual |
| audit/audit_<timestamp>.json | trilha completa: antes/depois, hashes e contexto |

## 6. Modos de execucao
- Interativo: escolha de arquivos e confirmacao no terminal.
- Programatico: funcao apply_contamination(..., dry_run=True/False).

## 7. Fluxo recomendado
1. Rodar analyze_contamination.py.
2. Revisar/editar decisions template.
3. Marcar approved=true.
4. Executar set_contamination.py em dry_run.
5. Executar set_contamination.py real.
6. Retreinar modelos alterados.

## 8. Logging
- process_step: set_contamination - pipeline completo.
- Em erro, registra traceback no resultado.

## 9. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_set_contamination.py | 6 | preservacao de comentarios, dry_run, backup/audit e validacoes de consistencia |
