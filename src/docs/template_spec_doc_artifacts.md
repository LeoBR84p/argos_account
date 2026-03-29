# template_spec_doc_artifacts.md

Última versão em: 29/03/2026

## Padrão mestre para geração e revisao (LLM + revisor técnico)

---

## 0. Objetivo

Este spec define o contrato de documentação dos artefatos persistidos pelo pipeline de anomalias.

Escopo:

- outputs operacionais (`output/*.parquet`, `output/*.csv`);
- modelos serializados (`*.joblib`, `*.pt`);
- metadados (`*_meta.json`, `ik_meta.json`);
- artefatos transversais (`dict_iqr.json`, `ruler.json`, dicts de embedding, `result_benford.json`);
- arrays técnicos (`*.npy`) quando aplicavel.

Uso primario:

- padronizar a secao 8 dos `doc_model_*.md`;
- oferecer trilha de auditoria para monitoramento e revisao técnica.

---

## 1. Principios de documentação

1. **As-is first:** descrever o estado real do código/artefatos atuais.
2. **Legacy highlight:** registrar gaps e itens de transição sem ocultar divergencias.
3. **Schema unico + deltas:** definir contrato base por tipo e extensoes por modelo.
4. **Produtor-consumidor explicito:** todo artefato deve indicar quem gera e quem consome.
5. **Interpretabilidade operacional:** campos criticos devem ter leitura pratica para analista.

---

## 2. Estrategia de estrutura (hibrida)

Este pacote usa 1 spec mestre + documentos especializados:

1. `template_spec_doc_artifacts.md` (este arquivo): governança, escopo e regras gerais.
2. `template_doc_artifacts_catalogo.md`: inventario produtor-consumidor e status dos artefatos.
3. `template_doc_artifacts_schemas_operacionais.md`: schema de output/meta/model serialization.
4. `template_doc_artifacts_transversais.md`: ruler, dict_iqr, embeddings, benford e IK meta.
5. `template_doc_artifacts_checklist.md`: critérios de aceite e auditoria rápida.

Racional:

- evita documento unico excessivamente longo;
- reduz redundancia de schema entre modelos;
- facilita revisao incremental por dominio.

---

## 3. Convensoes obrigatorias

### 3.1 Naming e paths

- Nome de arquivo deve refletir artefato real em runtime.
- Evitar aliases silenciosos em documentação; quando houver, documentar claramente como legado.
- Exemplo relevante do projeto: `result_benford.json` (nome canonico atual).

### 3.2 Serializacao

- Parquet: compressão snappy (quando aplicavel).
- CSV: padrão BRL (`;`, decimal `,`) para consumo humano.
- Joblib: payload versionado por campos, com metadados de threshold/features.
- PT (PyTorch): checkpoints para modelos neurais.

### 3.3 Campo de score

- `atipico_degree` existe em todos os detectores votantes, mas escala/sinal variam por modelo.
- Toda documentação deve explicitar direção de anomalia (maior/menor mais anomalo).

---

## 4. Mapa de artefatos cobertos

Cobertura mínima deste pacote:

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

1. Ler o artefato real em `model_artifacts` e/ou `output`.
2. Partir do contrato base em `template_doc_artifacts_schemas_operacionais.md`.
3. Aplicar deltas do modelo (ex.: campos extras no meta, sinal de score, fallback fields).
4. Referenciar transversais em `template_doc_artifacts_transversais.md`.
5. Validar com `template_doc_artifacts_checklist.md`.

---

## 6. Regras de qualidade da documentação

- Nao inventar campos ausentes no payload real.
- Se um campo esperado nao existir, marcar como `GAP_AS_IS` e indicar impacto.
- Diferenciar claramente:
  - **Contrato atual (as-is)**;
  - **Melhoria sugerida (to-be)**.

---

## 7. Legado e transição

Itens historicos/ambiguidade devem ser documentados em bloco especifico de transição, nunca misturados ao contrato base sem aviso.

Exemplo do repositorio:

- coexistencia de dicts de embedding AE e IK em fases diferentes do pipeline (transição controlada).
- esse tipo de situacao deve entrar no checklist de inconsistências.

---

## 8. Critério de sucesso deste pacote

Este pacote esta correto quando:

1. Um revisor consegue mapear qualquer arquivo em `model_artifacts` e `output` para um contrato documentado.
2. A secao 8 de `doc_model_*.md` pode ser preenchida sem ambiguidade de schema.
3. Inconsistências conhecidas ficam explicitamente registradas e rastreaveis.
