# doc_analyze_ia.md

Última versão em: 23/09/2026

## 1. Identificação

- **Arquivo:** src/analyze_ia.py
- **Tipo:** Análise assistida por LLM sobre registros sinalizados
- **Execução típica:** execução sob demanda após geração do `analyze_ia_[periodo].csv`

## 2. Objetivo

O script src/analyze_ia.py enriquece registros previamente sinalizados como atípicos e gera explicações textuais de motivo de atipicidade via LLM (AWS Bedrock), mantendo os dados determinísticos calculados em Python como fonte principal.

## 3. Entradas

- CSV base: output/analyze_ia_[período].csv.
- Parquet base: output/analise_[período].parquet.
- Painel de score: input/processed/painel_score.parquet (via paths.PANEL_SCORE_PATH).
- Ledger bruto: input/lanc_contabeis_sap.parquet (via paths.RAW_LEDGER_PATH).
- Token AWS: arquivo .env.local no root com AWS_BEARER_TOKEN_BEDROC (ou AWS_BEARER_TOKEN_BEDROCK).

## 4. Saídas

Por padrão, o script sempre gera os 3 formatos em output/analyze/ (via paths.ANALYZE_DIR), sem timestamp no nome:

- analyze_ia_report_[período].html
- analyze_ia_report_[período].csv
- analyze_ia_report_[período].parquet

Características das saídas:

- CSV em UTF-8, separador ';' e formatação brasileira de datas/valores.
- Parquet com compressão snappy.
- HTML com cartões de explicação por registro.

## 5. Regras principais

- As chaves de junção são emp, no_doc e data_lancto (normalizadas).
- O script cruza o CSV alvo com o parquet de análise para obter features e sinais de modelos.
- O vínculo com id utiliza painel_score e heurística por menor diferença de mont_mi quando há múltiplos candidatos.
- A LLM só infere motivo/confiança; os campos analíticos seguem o cálculo determinístico em Python.
- Se o CSV de entrada tiver `score_r_pct` (gerado por `outcome_reader.py`), o campo é propagado para HTML/CSV/Parquet de saída. O valor é lido como número com PONTO decimal em pontos percentuais (`18.75`, `0.25`), o formato gravado pelo outcome_reader; texto com vírgula (`18,75`) é aceito como decimal BRL. Não há reescala de [0, 1] para %; o valor é limitado a [0, 100]. (Antes o parse BRL removia o ponto: `0.25` virava 25% e `18.75` virava 100%.)
- A chave de casamento com o painel é (emp, no_doc, data_lancto), a mesma do outcome_reader (documento = emp + no_doc).
- `score_r_pct` **não** é enviado no payload para a LLM.

## 6. Execução

Exemplos:

```bash
python src/analyze_ia.py
python src/analyze_ia.py --csv output/analyze_ia_202510-202512.csv
python src/analyze_ia.py --dry-run --limit 20
python src/analyze_ia.py --output-stem analyze_ia_report_custom
```

Argumentos relevantes:

- --csv: caminho do CSV de entrada. Se omitido, o script escolhe o analyze_ia_*.csv mais recente em output/.
- --csv (atalho): se informar apenas o nome do arquivo, o script tenta resolver em output/ automaticamente.
- --parquet: override do parquet de análise.
- --output-stem: nome base dos artefatos de saída.
- --dry-run: não chama LLM.
- --limit: limita registros processados.

## 7. Prompt LLM (AWS Bedrock)

O script monta o prompt na função `prompts_aws` e envia uma única mensagem para a API `converse`.

### 6.1 Prompt de sistema

Diretriz principal aplicada ao modelo:

- atuar como analista de anomalias contábeis com foco em explicabilidade;
- não recalcular sinais;
- não inventar dados;
- responder em JSON estrito.

### 6.2 Prompt de usuário

Inclui:

- contexto do projeto (detecção de atipicidade com modelos estatísticos/ML);
- regra de que os dados determinísticos em Python são a fonte da verdade;
- tarefa de inferir apenas motivo e confiança;
- catálogo textual dos modelos usados no ensemble, com nome exato, finalidade e padrão de anomalia procurado;
- glossário dos campos/features enviados no payload `Caso`;
- regras operacionais:
- não inventar campos/regras/valores;
- quando a evidência for insuficiente, explicitar isso no motivo;
- confiança no intervalo de 0 a 100;
- responder somente no formato JSON.

Formato exigido na resposta:
`{"motivo_atipicidade": "...", "confianca_ia": 0}`

### 6.3 Payload enviado no caso

O campo `Caso` do prompt recebe um JSON do registro com, entre outros, os campos:

- identificação e contexto: `emp`, `no_doc`, `data_lancto`, `unidade`, `id`;
- conta e valor: `no_conta`, `conta_contr`, `mont_mi`;
- sinais agregados: `n_modelos_sinalizado`, `modelos_detectaram`;
- estatísticas de referência: `media`, `mediana`, `lower_bound`, `upper_bound`;
- contexto adicional: `features_context`.

Campo explicitamente excluido do payload LLM:

- `score_r_pct` (usado apenas para exibição/exportação determinística).

Interpretação esperada de `features_context`:

- as chaves variam por registro;
- apenas chaves presentes devem ser consideradas;
- ausência de chave não deve ser tratada como evidência;
- os valores são determinísticos do pipeline (não devem ser recalculados pela LLM).

### 6.4 Catálogo de modelos no prompt

O prompt de usuário lista explicitamente os seguintes nomes (mesmo padrão enviado em `modelos_detectaram`):

- `iqr`, `isoforest`, `lof`, `autoencoder`, `tcnautoencoder`, `ecod`, `hbos`, `copod`, `benfordregression`, `kdeadaptive`, `eif`, `knn`, `fastabod`, `mcd`, `gmm`.

Para cada modelo, o texto informa:

- por que ele é usado no contexto de detecção;
- qual padrão de atipicidade ele tende a capturar (densidade, isolamento, cauda, reconstrução, distância, etc.).

### 6.5 Pós-processamento da resposta

- O retorno textual da LLM é parseado para JSON;
- `confianca_ia` é normalizada para o intervalo [0, 100];
- em caso de falha no parse, o texto bruto é reaproveitado como motivo.

### 6.6 Chamada Bedrock

- API: `converse`.
- O script envia uma única mensagem (`role=user`) contendo `prompt_system + "\n\n" + prompt_user`.
- Configuração de inferência atual: `temperature=0.1`, `topP=0.9`, `maxTokens=500`.

## 8. Dependências

- pandas, pyarrow, boto3.
- paths.py para resolução padronizada de diretórios e arquivos.
