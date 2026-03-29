# doc_set_contamination.md

Última versão em: 29/03/2026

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
3. contamination_new, quando informado, deve estar em [0.0001, 0.10].
4. analysis_file no metadata deve corresponder ao arquivo selecionado.
5. Campos opcionais de KDEAdaptive, quando presentes, sao validados:
    - size_buckets_enabled_new: boolean
    - size_bucket_q1_new: numerico em [0.05, 0.90]
    - size_bucket_q2_new: numerico em [0.10, 0.99] e maior que q1
    - size_bucket_min_groups_new: inteiro >= 1

## 4. Entradas

| Entrada | Tipo | Função |
| --- | --- | --- |
| contamination_elbow_analysis.json | JSON | referência técnica da análise |
| contamination_decisions_template_*.json | JSON | decisão aprovada do analista |
| src/config.py | Python | alvo de alteracao |

## 5. Saídas e efeitos

| Saída | Conteúdo |
| --- | --- |
| alteracao em src/config.py | novos valores de contamination por modelo |
| backup config.py.bak_{timestamp} | rollback manual |
| audit/audit_{timestamp}.json | trilha completa: antes/depois, hashes e contexto |

Observacao: quando houver alteracao opcional de KDEAdaptive, o audit registra os campos em changes_applied[].extra_updates.

## 6. Modos de execução

- Interativo: escolha de arquivos e confirmacao no terminal.
- Programatico: função apply_contamination(..., dry_run=True/False).

## 7. Fluxo recomendado

1. Rodar analyze_contamination.py.
2. Revisar/editar decisions template.
3. Marcar approved=true.
4. Executar set_contamination.py em dry_run.
5. Executar set_contamination.py real.
6. Retreinar modelos alterados.
7. Se KDEAdaptive recebeu ajuste de size buckets, retreinar KDEAdaptive para regenerar threshold(s) e meta coerentes.

## 8. Logging

- process_step: set_contamination - pipeline completo.
- Em erro, registra traceback no resultado.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_set_contamination.py | 6 | preservacao de comentarios, dry_run, backup/audit e validacoes de consistencia |
