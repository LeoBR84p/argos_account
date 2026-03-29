# template_doc_checklist.md

Última versão em: 29/03/2026

## Projeto contabil (BNDES)

## 1. Objetivo

Padronizar a geração e revisão da documentação técnica dos arquivos do projeto, garantindo rastreabilidade ao código, completude dos templates e qualidade mínima para aceite em revisão humana.

## 2. Escopo

Este roteiro cobre:

1. Pré-execução da rodada de documentação
2. Geração de cada documento por LLM
3. Revisão com critérios obrigatórios, recomendados e desqualificadores
4. Registro de pendências com marcador [VERIFICAR COM AUTOR]
5. Geração e manutenção do spec mestre em arquivo separado

## 3. Convenções operacionais

1. Todos os documentos gerados devem ser salvos em src/docs.
2. Regra de nomenclatura:
3. Não-modelo: doc_[nome].md
4. Calibração: doc_[nome].md
5. Modelo: doc_model_[nome sem underscore inicial].md
6. Config por grupo: doc_config_[grupo].md
7. Quando informação não estiver no código-fonte: usar exatamente [VERIFICAR COM AUTOR].
8. Nunca inferir valor de parâmetro sem confirmação no código.

## 4. Checklist recorrente por documento

### 4.1 Checklist de preparação

1. Confirmar arquivo-fonte alvo e tipo de template.
2. Ler arquivo-fonte completo antes de escrever qualquer seção.
3. Ler src/config.py quando o documento depende de parâmetros.
4. Ler src/paths.py e src/helpers.py quando o documento depende de IO/log.
5. Identificar testes relacionados em unit_tests.
6. Validar naming do arquivo de saída em src/docs.

### 4.2 Checklist de geração

1. Preencher 100% dos campos obrigatórios do template aplicável.
2. Incluir tabelas de parâmetros, inputs, outputs e campos de log quando exigido.
3. Incluir fórmulas exatas da implementação quando o template exigir matemática.
4. Descrever sinal do score sem ambiguidade: maior ou menor = mais anômalo.
5. Listar artefatos gerados e onde são consumidos.
6. Marcar lacunas com [VERIFICAR COM AUTOR], sem preencher com hipótese.
7. Em doc_features, deixar explícito quando o exemplo for simbólico.
8. Para modelos com parâmetro de contamination: documentar que a execução inicial usa valor padrão 0,25% (0.0025) e que a calibração posterior ocorre via analyze_contamination.py e set_contamination.py com decisão baseada em elbow.

### 4.3 Checklist de revisão obrigatória (go/no-go)

1. O1: Todos os campos do template presentes.
2. O2: Nenhuma informação inventada, rastreável ao código.
3. O3: Uso correto de [VERIFICAR COM AUTOR].
4. O4: Nome e local corretos em src/docs.
5. O5: Valores de parâmetros conferidos em src/config.py.
6. O5b: Para doc_config, cada parâmetro com Intuição, Efeito, Premissa e Referência.
7. O6: Dados de entrada e colunas efetivamente usadas conferem com código.

### 4.4 Checklist de qualidade recomendada

1. Atingir no mínimo 80% dos critérios R1 a R12.
2. Priorizar R2, R9 e R10 para modelos.
3. Priorizar R11 para doc_features.
4. Priorizar R12 para doc_ensembler.
5. Referências em formato ABNT + URL válida + existência confirmada da fonte.

### 4.5 Checklist de reprovação imediata

1. D1: Valor factual errado do código.
2. D2: Seção obrigatória ausente.
3. D3: Documento descreve arquivo diferente do nome do doc.
4. D4: URL de referência inválida/inacessível.
5. D5: Parâmetro em doc_config sem campo Referência.

## 5. Ordem de execução recomendada

1. doc_config_global.md
2. doc_config_periodos.md
3. doc_config_embeddings.md
4. doc_paths.md
5. doc_helpers.md
6. doc_ingestion.md
7. doc_features.md
8. doc_config_iqr.md + doc_model_iqr.md
9. doc_config_isoforest.md + doc_model_isoforest.md
10. doc_config_eif.md + doc_model_eif.md
11. doc_config_lof.md + doc_model_lof.md
12. doc_config_knn.md + doc_model_knn.md
13. doc_config_ecod.md + doc_model_ecod.md
14. doc_config_hbos.md + doc_model_hbos.md
15. doc_config_copod.md + doc_model_copod.md
16. doc_config_fastabod.md + doc_model_fastabod.md
17. doc_config_mcd.md + doc_model_mcd.md
18. doc_config_gmm.md + doc_model_gmm.md
19. doc_config_kdeadaptive.md + doc_model_kdeadaptive.md
20. doc_config_benfordregression.md + doc_model_benfordregression.md
21. doc_model_benford.md
22. doc_config_autoencoder.md + doc_model_autoencoder.md
23. doc_config_tcnautoencoder.md + doc_model_tcnautoencoder.md
24. doc_ensembler.md
25. doc_analyze_contamination.md
26. doc_set_contamination.md
27. doc_analyze_embedding.md
28. doc_set_embedding.md
29. doc_train_embedding_ik.md

## 6. Ajustes recomendados do spec para aderência ao repositório atual

1. Substituir apply_contamination.py por set_contamination.py.
2. Substituir embedding_size.py por analyze_embedding.py.
3. Substituir embedding_set.py por set_embedding.py.
4. Substituir train_isolation_kernel_embeddings.py por train_embedding_ik.py.
5. Incluir modelo benford clássico do arquivo src/models/_benford.py.
6. Ajustar regra textual de nome para modelos para doc_model_[nome].md, removendo ambiguidade.
7. Em config global, eliminar duplicidade conceitual de OOV_TOKEN e AUTO_TOKEN, citando valores finais vigentes em src/config.py.
8. Fixar escopo de modelos em 16 documentos de modelo (incluindo Benford clássico e BenfordRegression).

## 7. Template operacional para prompt de geração por LLM

Use este prompt-base para cada arquivo:

### 7.1 Prompt base

Você é responsável por gerar documentação técnica no padrão do projeto contabil (BNDES).

Regras absolutas:

1. Leia o arquivo-fonte completo antes de documentar.
2. Preencha todos os campos obrigatórios do template aplicável.
3. Não invente informações.
4. Quando a informação não puder ser inferida do código, escreva [VERIFICAR COM AUTOR].
5. Use linguagem mista PT/EN: explicações em português, termos técnicos em inglês.
6. Formato Markdown com headers e tabelas.
7. Referências bibliográficas obrigatoriamente em formato ABNT.
8. Aplicar regra anti-alucinação de referência: confirmar que a fonte existe, abre e contém o conteúdo associado ao parâmetro/algoritmo.

Tarefa:

1. Arquivo-fonte alvo: [ARQUIVO]
2. Tipo de template: [MODELO | CALIBRACAO | NAO-MODELO | INFRA | CONFIG]
3. Caminho de saída obrigatório: src/docs/[NOME_DO_DOC]

Validação final antes de encerrar:

1. Conferir nome e local de saída.
2. Conferir parâmetros em src/config.py.
3. Conferir campos de entrada e saída no código-fonte.
4. Conferir se todos os campos do template foram preenchidos.
5. Conferir se os tempos informados vieram do log de execução benchmark e não de estimativa ad hoc.
6. Registrar no documento de benchmark: máquina, recursos e configurações relevantes (ex: N_JOBS, caps e batch sizes do config.py).
7. Para modelos com contamination, conferir se o doc registra explicitamente o fluxo: default 0,25% -> analyze_contamination.py -> set_contamination.py (elbow).

## 8. Critérios de aceite da rodada

1. 100% dos critérios obrigatórios O1-O6 atendidos.
2. Pelo menos 80% dos recomendados R1-R12 atendidos.
3. Zero ocorrência de D1-D5.
4. Pendências com [VERIFICAR COM AUTOR] registradas em lista final.

## 9. Controle de execução por item

| Item | Arquivo-fonte | Doc alvo | Status | Revisor | Data | Pendências |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | src/config.py (global) | src/docs/doc_config_global.md | TODO |  |  |  |
| 2 | src/config.py (períodos) | src/docs/doc_config_periodos.md | TODO |  |  |  |
| 3 | src/config.py (embeddings) | src/docs/doc_config_embeddings.md | TODO |  |  |  |

## 10. Observações

1. Este roteiro é o controle operacional.
2. O spec completo de documentação continua sendo a referência principal de conteúdo.
3. Em caso de conflito entre este roteiro e o código-fonte, prevalece o código-fonte.

## 11. Decisões fechadas nesta sessão

1. O spec mestre será mantido em arquivo separado como template de referência.
2. O escopo final é de 16 modelos documentados.
3. Tempos de execução devem ser extraídos dos logs de benchmark já existentes; o texto deve afirmar explicitamente a origem no log.
4. Todo benchmark deve registrar ambiente: notebook com AMD Ryzen 5 5600U (6c/12t), 16 GB RAM DDR4 3200 MHz, AMD Radeon Graphics integrada, SSD 238 GB, SO 64 bits.
5. Além do hardware, registrar recursos e limites de execução definidos no config.py (ex: N_JOBS, TRAINING_ROWS_CAP, SCORE_BATCH_SIZE e parâmetros equivalentes por modelo).
6. Referências devem ser apresentadas em ABNT e validadas com regra anti-alucinação (existência e aderência do conteúdo).
7. Em doc_features, exemplos podem ser simbólicos, desde que explicitamente marcados como simbólicos.
