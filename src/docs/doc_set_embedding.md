# doc_set_embedding.md

## 1. Identificacao
- **Arquivo:** set_embedding.py
- **Tipo:** Aplicador controlado de IK_EMBEDDING_DIM em config.py
- **Execucao tipica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo
Aplicar a decisao de IK_EMBEDDING_DIM com validacao forte, backup e auditoria.

## 3. Regras de validacao
1. _metadata.approved deve ser true.
2. _metadata.analysis_file deve corresponder ao analysis selecionado.
3. ik_embedding_dim deve ser numerico inteiro no intervalo [5, 50].
4. valor atual de IK_EMBEDDING_DIM no config deve ser inteiro valido.

## 4. Entradas

| Entrada | Tipo | Funcao |
|---|---|---|
| embedding_size_analysis_*.json | JSON | referencia tecnica |
| embedding_decisions*.json | JSON | decisao aprovada |
| src/config.py | Python | alvo da atualizacao |

## 5. Saidas e efeitos

| Saida | Conteudo |
|---|---|
| alteracao em src/config.py | novo IK_EMBEDDING_DIM |
| audit/audit_emb_<timestamp>.json | trilha de aplicacao e hashes |
| backup opcional de config.py | salvo quando ha mudanca efetiva |

## 6. Modos de uso
- Interativo: seleciona arquivos automaticamente na pasta analyze.
- CLI: --analysis-file, --decisions-file e --no-confirm.

## 7. Fluxo recomendado
1. Rodar analyze_embedding.py.
2. Revisar/assinar template de decisao.
3. Rodar set_embedding.py.
4. Reexecutar train_embedding_ik.py.
5. Retreinar modelos consumidores de IK (IF, EIF, kNN, LOF).

## 8. Logging
- process_step: set_embedding - pipeline completo.
- Em erro, registra traceback no resultado.

## 9. Testes disponiveis

| Arquivo de teste | Numero de testes | O que cobre |
|---|---|---|
| unit_tests/test_set_embedding.py | 6 | validacoes de tipo/faixa, no-change audit, preservacao de comentario e contexto de execucao |
