# Plano de Implementacao - Execucao Local e AWS (S3) com Orquestrador

## Premissas definidas

1. Padrao de execucao e local.
2. Execucao em AWS depende de flag: `AWS=True`.
3. Quando `AWS=True`, o modo de dados e S3; quando `AWS=False`, modo local.
4. Input parquet sera equivalente a `lanc_contabeis_sap.parquet`, com caminho fornecido posteriormente.
5. Saidas devem ir para `auditt`, `output` e `log` no mesmo caminho-base S3.
6. Artefatos de modelos devem ir para pasta `models` no mesmo caminho-base S3.
7. Em AWS, nao implementar fluxo de `analyze_ia.py`.
8. Na imagem Docker, nao incluir artefatos atuais de `models/artifacts`.
9. Deploy: imagem no ECR, execucao via ECS, infraestrutura em EC2 AWS.
10. Estrategia de leitura S3 escolhida: opcao A (`s3://` direto com `s3fs`).

---

## Escopo por fase (revisado)

## Fase 1 - Definicoes funcionais e fluxo

### 1.1 Input
- Arquivo parquet compativel com `lanc_contabeis_sap.parquet`.
- Caminho final sera informado pelo usuario posteriormente.
- Planejar suporte a path parametrizado (sem hardcode).

### 1.2 Pipeline completo com orquestracao e paralelismo
- Apos preparo de features e calculo de embeddings:
  - Modelos probabilisticos executam em paralelo.
  - Limite de concorrencia: ate 3 modelos por vez.
  - Com fila ordenada de execucao.
- Ao final dos probabilisticos:
  - Executar `autoencoder`.
  - Executar `tcn`.
- Nao incluir analise de K para embedding.
- Nao incluir analise de contamination nesta orquestracao.

### 1.3 Saidas e artefatos no S3
- Persistir em S3 (quando AWS=True):
  - `auditt/`
  - `output/`
  - `log/`
  - `models/` (artefatos)
- Todos sob o mesmo caminho-base S3 configurado por variavel de ambiente.

---

## Fase 2 - Chaveamento de ambiente

### Objetivo
Adicionar mecanismo explicito para alternar ambiente:

- `AWS=True` -> modo S3.
- `AWS=False` -> modo local (default).

### Regras
- Padrao deve continuar local (`AWS=False`).
- Quando `AWS=True`, nao implementar o item 2.4 anterior (conforme solicitado).
- Chaveamento deve ser centralizado e simples de auditar.

---

## Fase 3 - Ajustes de codigo por arquivo (planejado)

### `paths.py`
- Criar opcao de uso da AWS.
- Resolver paths conforme `AWS=True|False`.
- Em AWS, mapear base S3 e subpastas (`auditt`, `output`, `log`, `models`).
- Em local, manter diretorios locais ja existentes.

### `ingestion.py`
- Adicionar selecao `local|s3`.
- Implementar leitura de parquet via `s3://` com `s3fs` quando AWS=True.
- Adicionar validacoes de schema/input (colunas minimas e checks essenciais).

### `config.py`
- Ajustes para melhor uso da g5.xlarge:
  - Permitir modo CUDA.
  - Ajuste de batch size com cuidado de memoria.
  - Aumentar numero de workers para reduzir tempo.
  - Manter checkpoints para redes neurais.
- Restricoes:
  - Nao simplificar/alterar configuracao dos modelos classicos (item 6.2).
  - Manter parametros-base, apenas habilitar melhor uso de CUDA/workers (item 6.3).
  - Item 6.4 sera definido pelo usuario.
  - Nao alterar item 6.5.

### `analyze_ia.py`
- Nao implementar para execucao AWS (ignorar em fluxo AWS).

### `requirements.txt`
- Garantir pacotes para S3/parquet no container:
  - `s3fs`
  - `pyarrow`
  - `boto3` (se ja existir, apenas validar versao/compatibilidade)

### `README.md`
- Documentar modo local (default) versus AWS.
- Explicar dependencia da flag `AWS=True`.
- Documentar imagem no ECR, acionamento ECS em EC2.
- Deixar explicito que `analyze_ia` nao entra no fluxo AWS.

---

## Fase 4 - Container e execucao AWS

- Construir imagem sem embutir `models/artifacts` atuais.
- Publicar imagem no ECR.
- Rodar via ECS com instancia EC2.
- Injecao de variaveis de ambiente para `AWS`, paths S3 e parametros de execucao.

---

## Fase 5 - Operacao AWS (revisado)

- Manter fase, porem:
  - Ignorar 5.4
  - Ignorar 5.5

---

## Fase 6 - Otimizacoes para g5.xlarge (A10G 24GB)

- Habilitar execucao com CUDA para redes neurais.
- Ajustar batch/workers com foco em throughput sem estouro de VRAM.
- Manter checkpoints no treinamento.
- Evitar overfit:
  - nao inflar capacidade de modelo sem necessidade;
  - priorizar estabilidade de treino e monitoramento de perda.
- Restricoes ja acordadas:
  - 6.2 nao alterar configuracao dos modelos para simplificar.
  - 6.3 manter parametros, habilitar CUDA e mais workers.
  - 6.4 definido pelo usuario.
  - 6.5 nao alterar.

---

## Fase 7

- Pular fase 7 (conforme solicitado).

---

## Orquestracao - `maestro.py` (planejado)

Criar `maestro.py` para sequenciar pipeline, sem analises de K/contamination:

1. Preparar features.
2. Calcular embeddings.
3. Rodar probabilisticos com:
   - fila ordenada;
   - paralelismo maximo = 3.
4. Ao final, rodar:
   - `autoencoder`;
   - `tcn`.
5. Consolidar outputs e logs no destino local/S3 conforme flag AWS.

---

## Variaveis de ambiente sugeridas

- `AWS` = `True|False` (default `False`)
- `S3_BASE_URI` = `s3://bucket/prefix`
- `S3_INPUT_PARQUET_URI` = URI do parquet de entrada
- `S3_OUTPUT_PREFIX` (opcional)
- `S3_LOG_PREFIX` (opcional)
- `S3_AUDIT_PREFIX` (opcional)
- `S3_MODELS_PREFIX` (opcional)
- `USE_CUDA` = `True|False`
- `NUM_WORKERS` = inteiro
- `BATCH_SIZE` = inteiro

---

## Pontos de atencao

1. Evitar regressao do modo local (default).
2. Garantir que `AWS=True` nao tente caminhos locais.
3. Validar permissoes IAM para leitura/escrita em S3.
4. Confirmar consistencia de nomenclatura `audit` vs `auditt` conforme regra de destino definida.
5. Nao executar `analyze_ia.py` no fluxo AWS.
6. Nao embarcar `models/artifacts` legados na imagem Docker.

---

## Duvidas remanescentes

Nenhuma duvida bloqueante para iniciar implementacao tecnica.
Apenas definicoes operacionais pendentes do usuario para execucao final:
1. URI final do parquet de entrada no S3.
2. Prefixo-base final no S3 para `audit/output/log/models`.
3. Ordem exata da fila dos modelos probabilisticos no `maestro.py`.
