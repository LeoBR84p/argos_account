# doc_set_embedding.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/set_embedding.py
- **Tipo:** Aplicador controlado de IK_EMBEDDING_DIM em config.py
- **Execução típica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo

Aplicar a decisão de IK_EMBEDDING_DIM com validação forte, backup e auditoria.

## 3. Regras de validação

1. _metadata.approved deve ser true.
2. _metadata.analysis_file deve corresponder ao analysis selecionado (caminho absoluto normalizado com `os.path.normcase`: ignora a caixa só no Windows).
3. ik_embedding_dim deve ser numerico inteiro no intervalo [5, 50].
4. valor atual de IK_EMBEDDING_DIM no config deve ser inteiro valido.

## 4. Entradas

| Entrada | Tipo | Função |
| --- | --- | --- |
| embedding_size_analysis_*.json | JSON | referência técnica |
| embedding_decisions*.json | JSON | decisão aprovada |
| src/config.py | Python | alvo da atualização |

## 5. Saídas e efeitos

| Saída | Conteúdo |
| --- | --- |
| alteracao em src/config.py | novo IK_EMBEDDING_DIM (gravação atômica preservando as permissões do arquivo) |
| audit/audit_emb_{timestamp}.json | trilha de aplicacao e hashes (audit/ na raiz do projeto, `paths.PROJ_DIR`) |
| backup opcional de config.py | salvo quando ha mudanca efetiva |

## 6. Modos de uso

- Interativo: lista análises e decisões (*embedding*decision*.json) somente em output/analyze.
- CLI: --analysis-file, --decisions-file e --no-confirm.

## 7. Fluxo recomendado

1. Rodar analyze_embedding.py.
2. Revisar/assinar template de decisão.
3. Rodar set_embedding.py.
4. Reexecutar train_embedding_ik.py.
5. Retreinar modelos consumidores de IK (IF, EIF, kNN, LOF).

## 8. Logging

- process_step: set_embedding - pipeline completo.
- Erros de validação: stderr + evento JSON `set_embedding - validacao` (resultado `erro: ...`); avisos: console + evento `aviso: ...`.
- Em erro, registra traceback no resultado.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_set_embedding.py | 36 | validacoes de tipo/faixa, no-change audit, preservacao de comentario, permissões do config, caixa do caminho, mensagens em stderr/evento JSON e contexto de execução |
