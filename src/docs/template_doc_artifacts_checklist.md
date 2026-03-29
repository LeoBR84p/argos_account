# template_doc_artifacts_checklist.md

Última versão em: 29/03/2026

## Revisao técnica para secao 8 dos docs de modelo

---

## 1. Critérios de aceite (A)

| ID | Critério | Como verificar |
| --- | --- | --- |
| A1 | Output (`parquet/csv`) documentado com schema mínimo | comparar doc com payload real em `output/` |
| A2 | Direção de `atipico_degree` declarada corretamente | conferir formula no código do modelo |
| A3 | Threshold e regra de classificação documentados | conferir no trecho de classificação do modelo |
| A4 | Model payload (`joblib/pt`) com campos obrigatorios descritos | conferir em `model_artifacts/*` |
| A5 | Meta JSON com campos base + deltas do modelo | conferir em `*_meta.json` |
| A6 | Dependencias transversais citadas (`dict_iqr`, `ruler`, embeddings, benford/ik) | conferir imports/paths do modelo |
| A7 | Nome de arquivo canonico alinhado com runtime | conferir `src/paths.py` |
| A8 | Para modelos IK (IF/EIF/LOF/kNN), dicts IK explicitados | conferir uso de `DICT_ACCOUNT_IK_PATH` e `DICT_UNIT_IK_PATH` |
| A9 | Para TCN, `.npy` técnicos documentados (quando usados) | conferir persistência no `_tcnautoencoder.py` |
| A10 | Gaps as-is claramente marcados | procurar tag `GAP_AS_IS` |

---

## 2. Critico disqualificador (D)

| ID | Falha | Impacto |
| --- | --- | --- |
| D1 | Direção de score invertida na explicacao | analista interpreta risco ao contrario |
| D2 | Schema inventado sem base no payload real | perda de confiabilidade regulatoria |
| D3 | Nome de artefato divergente do runtime sem nota de transição | erro operacional de consumo |

---

## 3. Bloco de inconsistências detectadas no código (as-is)

### I1. Convivencia de dicts AE e IK em fases diferentes do pipeline

- Evidencia: modelos IF/EIF/LOF/kNN usam IK; `analyze_contamination.py` ainda referência dicts AE.
- Estado real: comportamento de transição legitimo.
- Acao recomendada: documentar explicitamente no catálogo como `TRANSITION`, sem tratar como bug por padrão.

### I2. `result_benford.json` com schema as-is diferente de modelos teoricos ampliados

- Evidencia: payload atual por grupo/teste (`1`, `2`, `12`) sem bloco `summary` formal unificado.
- Estado real: funcional para análise forense atual.
- Acao recomendada: manter descricao as-is e registrar possivel evolucao de schema como to-be.

---

## 4. Checklist rápido por modelo (execução de revisao)

1. Abrir `doc_model_<nome>.md`.
2. Validar secao 8 contra os artefatos reais do modelo.
3. Rodar critérios A1-A10.
4. Verificar se algum D1-D3 ocorre.
5. Registrar resultado final:
   - `APROVADO`
   - `APROVADO_COM_RESSALVAS`
   - `REPROVADO`

---

## 5. Template de parecer do revisor

```text
Modelo: <nome>
Status: APROVADO | APROVADO_COM_RESSALVAS | REPROVADO
Achados criticos: <lista ou nenhum>
Gaps as-is: <lista>
Acoes recomendadas: <lista objetiva>
```
