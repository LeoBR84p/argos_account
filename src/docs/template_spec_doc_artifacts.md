# Spec de Documentacao — Artefatos do Projeto contabil (BNDES)
## Padrao mestre para geracao e revisao (LLM + revisor tecnico)

---

## 0. Objetivo

Este spec define o contrato de documentacao dos artefatos persistidos pelo pipeline de anomalias.

Escopo:
- outputs operacionais (`output/*.parquet`, `output/*.csv`);
- modelos serializados (`*.joblib`, `*.pt`);
- metadados (`*_meta.json`, `ik_meta.json`);
- artefatos transversais (`dict_iqr.json`, `ruler.json`, dicts de embedding, `result_benford.json`);
- arrays tecnicos (`*.npy`) quando aplicavel.

Uso primario:
- padronizar a secao 8 dos `doc_model_*.md`;
- oferecer trilha de auditoria para monitoramento e revisao tecnica.

---

## 1. Principios de documentacao

1. **As-is first:** descrever o estado real do codigo/artefatos atuais.
2. **Legacy highlight:** registrar gaps e itens de transicao sem ocultar divergencias.
3. **Schema unico + deltas:** definir contrato base por tipo e extensoes por modelo.
4. **Produtor-consumidor explicito:** todo artefato deve indicar quem gera e quem consome.
5. **Interpretabilidade operacional:** campos criticos devem ter leitura pratica para analista.

---

## 2. Estrategia de estrutura (hibrida)

Este pacote usa 1 spec mestre + documentos especializados:

1. `template_spec_doc_artifacts.md` (este arquivo): governanca, escopo e regras gerais.
2. `template_doc_artifacts_catalogo.md`: inventario produtor-consumidor e status dos artefatos.
3. `template_doc_artifacts_schemas_operacionais.md`: schema de output/meta/model serialization.
4. `template_doc_artifacts_transversais.md`: ruler, dict_iqr, embeddings, benford e IK meta.
5. `template_doc_artifacts_checklist.md`: criterios de aceite e auditoria rapida.

Racional:
- evita documento unico excessivamente longo;
- reduz redundancia de schema entre modelos;
- facilita revisao incremental por dominio.

---

## 3. Convensoes obrigatorias

### 3.1 Naming e paths

- Nome de arquivo deve refletir artefato real em runtime.
- Evitar aliases silenciosos em documentacao; quando houver, documentar claramente como legado.
- Exemplo relevante do projeto: `result_benford.json` (nome canonico atual).

### 3.2 Serializacao

- Parquet: compressao snappy (quando aplicavel).
- CSV: padrao BRL (`;`, decimal `,`) para consumo humano.
- Joblib: payload versionado por campos, com metadados de threshold/features.
- PT (PyTorch): checkpoints para modelos neurais.

### 3.3 Campo de score

- `atipico_degree` existe em todos os detectores votantes, mas escala/sinal variam por modelo.
- Toda documentacao deve explicitar direcao de anomalia (maior/menor mais anomalo).

---

## 4. Mapa de artefatos cobertos

Cobertura minima deste pacote:

- Outputs por modelo (`*.parquet` / `*.csv`)
- Model payloads (`*.joblib` / `*.pt`)
- Meta JSON por modelo (`*_meta.json`)
- `dict_iqr.json` e `ruler.json`
- Dicts de embedding AE/IK/TCN
- `result_benford.json`
- `ik_meta.json`
- Arrays `tcnautoencoder_* .npy`

---

## 5. Como usar este spec para preencher `doc_model_*.md`

Ao preencher secao de artefatos em um doc de modelo:

1. Ler o artefato real em `src/models/artifacts` e/ou `output`.
2. Partir do contrato base em `template_doc_artifacts_schemas_operacionais.md`.
3. Aplicar deltas do modelo (ex.: campos extras no meta, sinal de score, fallback fields).
4. Referenciar transversais em `template_doc_artifacts_transversais.md`.
5. Validar com `template_doc_artifacts_checklist.md`.

---

## 6. Regras de qualidade da documentacao

- Nao inventar campos ausentes no payload real.
- Se um campo esperado nao existir, marcar como `GAP_AS_IS` e indicar impacto.
- Diferenciar claramente:
  - **Contrato atual (as-is)**;
  - **Melhoria sugerida (to-be)**.

---

## 7. Legado e transicao

Itens historicos/ambiguidade devem ser documentados em bloco especifico de transicao, nunca misturados ao contrato base sem aviso.

Exemplo do repositorio:
- coexistencia de dicts de embedding AE e IK em fases diferentes do pipeline (transicao controlada).
- esse tipo de situacao deve entrar no checklist de inconsistencias.

---

## 8. Criterio de sucesso deste pacote

Este pacote esta correto quando:

1. Um revisor consegue mapear qualquer arquivo em `src/models/artifacts` e `output` para um contrato documentado.
2. A secao 8 de `doc_model_*.md` pode ser preenchida sem ambiguidade de schema.
3. Inconsistencias conhecidas ficam explicitamente registradas e rastreaveis.
