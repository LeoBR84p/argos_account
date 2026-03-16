import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import ensembler


def _as_float(value: Any) -> float:
    return float(pd.to_numeric(value, errors="coerce"))


def _as_int(value: Any) -> int:
    return int(_as_float(value))


class TestEnsembler(unittest.TestCase):
    def setUp(self):
        self.keys_cols = ["emp", "no_doc", "data_lancto_key"]
        self.base = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "emp": ["E1", "E1", "E2"],
                "no_doc": ["D1", "D2", "D3"],
                "data_lancto_key": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
            }
        )

    def test_select_qualified_keys(self):
        """Verifica que apenas chaves presentes em pelo menos min_models sao selecionadas."""
        iqr = self.base.iloc[[0, 1]]
        iso = self.base.iloc[[0, 2]]
        lof = self.base.iloc[[0]]
        ae = self.base.iloc[[0, 2]]
        tcn = self.base.iloc[[1]]
        ecod = self.base.iloc[[2]]
        hbos = self.base.iloc[[0, 1, 2]]
        copod = self.base.iloc[[0, 2]]
        benfordregression = self.base.iloc[[0, 1]]
        kdeadaptive = self.base.iloc[[1, 2]]
        eif = self.base.iloc[[0, 2]]
        knn = self.base.iloc[[0, 1]]
        fastabod = self.base.iloc[[0, 2]]
        mcd = self.base.iloc[[1, 2]]
        gmm = self.base.iloc[[0, 1]]
        out = ensembler._select_qualified_keys(iqr, iso, lof, ae, tcn, ecod, hbos, copod, benfordregression, kdeadaptive, eif, knn, fastabod, mcd, gmm, min_models=4)
        self.assertEqual(len(out), 3)
        self.assertEqual(set(out["no_doc"].tolist()), {"D1", "D2", "D3"})

    def test_filter_by_keys(self):
        """Verifica filtragem por chaves e retorno vazio quando alguma entrada esta vazia."""
        keys = self.base.loc[[0], self.keys_cols].copy()
        out = ensembler._filter_by_keys(self.base, keys)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["id"], "1")
        self.assertEqual(len(ensembler._filter_by_keys(self.base, keys.iloc[0:0])), 0)
        self.assertEqual(len(ensembler._filter_by_keys(self.base.iloc[0:0], keys)), 0)

    def test_apply_totally_atypical_rule(self):
        """Verifica regra TOTALLY_ATYPICAL habilitada e desabilitada com contagem de grupos removidos."""
        df = pd.DataFrame(
            {
                "emp": ["E1", "E1", "E2"],
                "no_doc": ["D1", "D1", "D2"],
                "data_lancto": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
                "signal": [1, 0, 1],
            }
        )
        same, dropped = ensembler._apply_totally_atypical_rule(df.copy(), enabled=False)
        self.assertEqual(len(same), 3)
        self.assertEqual(dropped, 0)
        filtered, dropped2 = ensembler._apply_totally_atypical_rule(df.copy(), enabled=True)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(dropped2, 1)

    def test_collect_signal_ids(self):
        """Verifica uniao de ids sem duplicidade e tolerancia a frames vazios."""
        df1 = pd.DataFrame({"id": ["1", "2"]})
        df2 = pd.DataFrame({"id": ["2", "3"]})
        out = ensembler._collect_signal_ids(df1, df2, pd.DataFrame(columns=["id"]), pd.DataFrame())
        self.assertEqual(out, {"1", "2", "3"})

    def test_sort_consolidated_output_by_case_model_votes_then_date_id(self):
        """Verifica ordenacao por votos de modelos por caso (desc), depois data e id (asc)."""
        df = pd.DataFrame(
            {
                "id": ["2", "1", "4", "3"],
                "emp": ["E1", "E1", "E2", "E2"],
                "no_doc": ["D1", "D1", "D2", "D2"],
                "data_lancto": pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01", "2024-01-01"]),
                "atipico_iqr": [1, 1, 1, 1],
                "atipico_isoforest": [1, 1, 0, 0],
                "atipico_lof": [0, 0, 1, 1],
            }
        )
        out = ensembler._sort_consolidated_output(df)
        self.assertEqual(out["id"].tolist(), ["1", "3", "4", "2"])

    def test_build_iqr_features(self):
        """Verifica construcao de features IQR para casos vazio e valido."""
        empty = ensembler._build_iqr_features(pd.DataFrame())
        self.assertIn("atipico_iqr", empty.columns)
        df = pd.DataFrame({"id": ["1"], "atipico_degree": [2.5], "upper_bound": [9], "lower_bound": [1]})
        out = ensembler._build_iqr_features(df)
        self.assertEqual(_as_int(out.loc[0, "atipico_iqr"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_iqr"]), 2.5, places=4)

    def test_build_isoforest_features(self):
        """Verifica construcao de features do Isolation Forest para casos vazio e valido."""
        empty = ensembler._build_isoforest_features(pd.DataFrame())
        self.assertIn("atipico_isoforest", empty.columns)
        out = ensembler._build_isoforest_features(pd.DataFrame({"id": ["1"], "atipico_degree": [0.7]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_isoforest"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_isoforest"]), 0.7, places=4)

    def test_build_lof_features(self):
        """Verifica construcao de features do LOF para casos vazio e valido."""
        empty = ensembler._build_lof_features(pd.DataFrame())
        self.assertIn("atipico_lof", empty.columns)
        out = ensembler._build_lof_features(pd.DataFrame({"id": ["1"], "atipico_degree": [0.9]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_lof"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_lof"]), 0.9, places=4)

    def test_build_autoencoder_features(self):
        """Verifica construcao de features do autoencoder incluindo colunas SHAP quando disponiveis."""
        shap_cols = ["shap_mont_mi_z"]
        empty = ensembler._build_autoencoder_features(pd.DataFrame(), shap_cols)
        self.assertIn("shap_mont_mi_z", empty.columns)
        df = pd.DataFrame({"id": ["1"], "atipico_degree": [1.3], "shap_mont_mi_z": [0.2]})
        out = ensembler._build_autoencoder_features(df, shap_cols)
        self.assertEqual(_as_int(out.loc[0, "atipico_autoencoder"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "shap_mont_mi_z"]), 0.2, places=4)

    def test_build_tcn_features(self):
        """Verifica renomeacao das colunas SHAP do TCN e consolidacao por id."""
        mapping = {
            "shap_peak_timestep": "shap_tcn_peak_timestep",
            "shap_peak_contribution": "shap_tcn_peak_contribution",
            "shap_mont_mi_z": "shap_tcn_mont_mi_z",
        }
        df = pd.DataFrame(
            {
                "id": ["1"],
                "atipico_degree": [1.7],
                "shap_peak_timestep": [4],
                "shap_peak_contribution": [0.55],
                "shap_mont_mi_z": [0.12],
            }
        )
        out = ensembler._build_tcn_features(df, mapping)
        self.assertEqual(_as_int(out.loc[0, "atipico_tcnautoencoder"]), 1)
        self.assertEqual(_as_int(out.loc[0, "shap_tcn_peak_timestep"]), 4)
        self.assertAlmostEqual(_as_float(out.loc[0, "shap_tcn_peak_contribution"]), 0.55, places=4)

    def test_build_ecod_features(self):
        """Verifica construcao de features do ECOD para casos vazio e valido."""
        empty = ensembler._build_ecod_features(pd.DataFrame())
        self.assertIn("atipico_ecod", empty.columns)
        out = ensembler._build_ecod_features(pd.DataFrame({"id": ["1"], "atipico_degree": [1.1]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_ecod"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_ecod"]), 1.1, places=4)

    def test_build_hbos_features(self):
        """Verifica construcao de features do HBOS para casos vazio e valido."""
        empty = ensembler._build_hbos_features(pd.DataFrame())
        self.assertIn("atipico_hbos", empty.columns)
        out = ensembler._build_hbos_features(pd.DataFrame({"id": ["1"], "atipico_degree": [1.4]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_hbos"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_hbos"]), 1.4, places=4)

    def test_build_avg_median_reference(self):
        """Verifica prioridade da referencia IQR e fallback por media nos demais modelos."""
        iqr = pd.DataFrame({"id": ["1"], "avg": [2.0], "median": [1.0]})
        iso = pd.DataFrame({"id": ["1", "2"], "avg": [3.0, 10.0], "median": [1.5, 9.0]})
        lof = pd.DataFrame({"id": ["2"], "avg": [14.0], "median": [13.0]})
        out = ensembler._build_avg_median_reference(
            iqr,
            iso,
            lof,
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
        )
        self.assertEqual(len(out), 2)
        row1 = out.loc[out["id"] == "1"].iloc[0]
        row2 = out.loc[out["id"] == "2"].iloc[0]
        self.assertAlmostEqual(_as_float(row1["avg"]), 2.0, places=4)
        self.assertAlmostEqual(_as_float(row1["median"]), 1.0, places=4)
        self.assertAlmostEqual(_as_float(row2["avg"]), 12.0, places=4)
        self.assertAlmostEqual(_as_float(row2["median"]), 11.0, places=4)

    def test_collapse_by_id(self):
        """Verifica colapso por id usando max sem perda de colunas numericas."""
        df = pd.DataFrame({"id": ["1", "1", "2"], "x": [1, 3, 2], "y": [4.0, 2.0, 1.0]})
        out = ensembler._collapse_by_id(df)
        self.assertEqual(len(out), 2)
        row1 = out.loc[out["id"] == "1"].iloc[0]
        self.assertEqual(_as_int(row1["x"]), 3)
        self.assertAlmostEqual(_as_float(row1["y"]), 4.0, places=4)

    def test_assemble_output_with_tcn_ecod_hbos_copod_benfordregression_kdeadaptive(self):
        """Verifica consolidacao final com flags de TCN, ECOD, HBOS, COPOD, BenfordRegression e KDEAdaptive."""
        scoped_score_df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "emp": ["E1", "E1"],
                "no_doc": ["D1", "D2"],
                "tipo_doc": ["AA", "BB"],
                "no_conta_5d": ["10000", "20000"],
                "area_depto": ["ADM", "FIN"],
                "data_lancto": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "mont_mi": [10.0, 20.0],
                "dias_ultimo": [1, 2],
                "e_primeiro": [0, 1],
                "tipo_doc_hot": [1, 0],
            }
        )
        iqr_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [3.0], "avg": [2.0], "median": [1.0]})
        isoforest_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [2.0]})
        lof_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [1.5]})
        autoencoder_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [1.2], "shap_mont_mi_z": [0.3]})
        tcn_df = pd.DataFrame(
            {
                "id": ["1"],
                "atipico": [1],
                "atipico_degree": [0.8],
                "shap_peak_timestep": [3],
                "shap_peak_contribution": [0.4],
                "shap_mont_mi_z": [0.15],
            }
        )
        ecod_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [0.9]})
        hbos_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [0.6]})
        copod_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [0.7]})
        benfordregression_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [0.95]})
        kdeadaptive_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [1.25]})
        eif_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [1.05]})
        knn_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [1.10]})
        fastabod_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [-0.001]})
        mcd_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [2.25]})
        gmm_df = pd.DataFrame({"id": ["1"], "atipico": [1], "atipico_degree": [3.25]})
        mapping = ensembler._build_tcn_shap_mapping(tcn_df)
        out = ensembler._assemble_output(
            scoped_score_df=scoped_score_df,
            iqr_df=iqr_df,
            isoforest_df=isoforest_df,
            lof_df=lof_df,
            autoencoder_df=autoencoder_df,
            tcn_autoencoder_df=tcn_df,
            ecod_df=ecod_df,
            hbos_df=hbos_df,
            copod_df=copod_df,
            benfordregression_df=benfordregression_df,
            kdeadaptive_df=kdeadaptive_df,
            eif_df=eif_df,
            knn_df=knn_df,
            fastabod_df=fastabod_df,
            mcd_df=mcd_df,
            gmm_df=gmm_df,
            shap_columns=["shap_mont_mi_z"],
            tcn_shap_mapping=mapping,
        )
        row = out.loc[out["no_doc"] == "D1"].iloc[0]
        self.assertEqual(_as_int(row["signal"]), 1)
        self.assertEqual(_as_int(row["atipico_tcnautoencoder"]), 1)
        self.assertEqual(_as_int(row["atipico_ecod"]), 1)
        self.assertEqual(_as_int(row["atipico_hbos"]), 1)
        self.assertEqual(_as_int(row["atipico_copod"]), 1)
        self.assertEqual(_as_int(row["atipico_benfordregression"]), 1)
        self.assertEqual(_as_int(row["atipico_kdeadaptive"]), 1)
        self.assertEqual(_as_int(row["atipico_eif"]), 1)
        self.assertEqual(_as_int(row["atipico_knn"]), 1)
        self.assertEqual(_as_int(row["atipico_fastabod"]), 1)
        self.assertEqual(_as_int(row["atipico_mcd"]), 1)
        self.assertEqual(_as_int(row["atipico_gmm"]), 1)
        self.assertEqual(_as_int(row["shap_tcn_peak_timestep"]), 3)
        self.assertAlmostEqual(_as_float(row["shap_tcn_mont_mi_z"]), 0.15, places=4)

    def test_build_copod_features(self):
        """Verifica construcao de features do COPOD para casos vazio e valido."""
        empty = ensembler._build_copod_features(pd.DataFrame())
        self.assertIn("atipico_copod", empty.columns)
        out = ensembler._build_copod_features(pd.DataFrame({"id": ["1"], "atipico_degree": [1.8]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_copod"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_copod"]), 1.8, places=4)

    def test_build_benfordregression_features(self):
        """Verifica construcao de features do BenfordRegression para casos vazio e valido."""
        empty = ensembler._build_benfordregression_features(pd.DataFrame())
        self.assertIn("atipico_benfordregression", empty.columns)
        out = ensembler._build_benfordregression_features(pd.DataFrame({"id": ["1"], "atipico_degree": [2.1]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_benfordregression"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_benfordregression"]), 2.1, places=4)

    def test_build_kdeadaptive_features(self):
        """Verifica construcao de features do KDEAdaptive para casos vazio e valido."""
        empty = ensembler._build_kdeadaptive_features(pd.DataFrame())
        self.assertIn("atipico_kdeadaptive", empty.columns)
        out = ensembler._build_kdeadaptive_features(pd.DataFrame({"id": ["1"], "atipico_degree": [1.7]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_kdeadaptive"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_kdeadaptive"]), 1.7, places=4)

    def test_build_eif_features(self):
        """Verifica construcao de features do EIF para casos vazio e valido."""
        empty = ensembler._build_eif_features(pd.DataFrame())
        self.assertIn("atipico_eif", empty.columns)
        out = ensembler._build_eif_features(pd.DataFrame({"id": ["1"], "atipico_degree": [1.6]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_eif"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_eif"]), 1.6, places=4)

    def test_build_knn_features(self):
        """Verifica construcao de features do kNN para casos vazio e valido."""
        empty = ensembler._build_knn_features(pd.DataFrame())
        self.assertIn("atipico_knn", empty.columns)
        out = ensembler._build_knn_features(pd.DataFrame({"id": ["1"], "atipico_degree": [1.9]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_knn"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_knn"]), 1.9, places=4)

    def test_build_fastabod_features(self):
        """Verifica construcao de features do FastABOD para casos vazio e valido."""
        empty = ensembler._build_fastabod_features(pd.DataFrame())
        self.assertIn("atipico_fastabod", empty.columns)
        out = ensembler._build_fastabod_features(pd.DataFrame({"id": ["1"], "atipico_degree": [-0.001]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_fastabod"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_fastabod"]), -0.001, places=6)

    def test_build_mcd_features(self):
        """Verifica construcao de features do MCD para casos vazio e valido."""
        empty = ensembler._build_mcd_features(pd.DataFrame())
        self.assertIn("atipico_mcd", empty.columns)
        out = ensembler._build_mcd_features(pd.DataFrame({"id": ["1"], "atipico_degree": [2.5]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_mcd"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_mcd"]), 2.5, places=6)

    def test_build_gmm_features(self):
        """Verifica construcao de features do GMM para casos vazio e valido."""
        empty = ensembler._build_gmm_features(pd.DataFrame())
        self.assertIn("atipico_gmm", empty.columns)
        out = ensembler._build_gmm_features(pd.DataFrame({"id": ["1"], "atipico_degree": [3.5]}))
        self.assertEqual(_as_int(out.loc[0, "atipico_gmm"]), 1)
        self.assertAlmostEqual(_as_float(out.loc[0, "atipico_degree_gmm"]), 3.5, places=6)

    def test_add_degree_percentiles(self):
        """Verifica normalizacao percentil por modelo apenas para registros atipicos daquele modelo."""
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4"],
                "atipico_knn": [1, 1, 0, 1],
                "atipico_degree_knn": [10.0, 20.0, 999.0, 30.0],
            }
        )
        out = ensembler._add_degree_percentiles(df)
        self.assertIn("atipico_degree_knn_pct", out.columns)
        self.assertAlmostEqual(_as_float(out.loc[out["id"] == "1", "atipico_degree_knn_pct"].iloc[0]), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(_as_float(out.loc[out["id"] == "2", "atipico_degree_knn_pct"].iloc[0]), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(_as_float(out.loc[out["id"] == "4", "atipico_degree_knn_pct"].iloc[0]), 1.0, places=6)
        self.assertEqual(_as_float(out.loc[out["id"] == "3", "atipico_degree_knn_pct"].iloc[0]), 0.0)

    def test_format_brl_number(self):
        """Verifica formatacao BRL para positivos, negativos, zero e NaN."""
        self.assertEqual(ensembler._format_brl_number(1234.5), "1.234,50")
        self.assertEqual(ensembler._format_brl_number(-12.34), "-12,34")
        self.assertEqual(ensembler._format_brl_number(0), "0,00")
        self.assertEqual(ensembler._format_brl_number(0.1234567, decimals=6), "0,123457")
        self.assertEqual(ensembler._format_brl_number(float("nan")), "")

    def test_save_csv_brl_preserves_id_as_categorical(self):
        """Verifica que id permanece textual (ex.: com zeros a esquerda) e nao recebe formatacao numerica BRL."""
        df = pd.DataFrame(
            {
                "id": ["000123"],
                "emp": ["E1"],
                "no_doc": ["D1"],
                "tipo_doc": ["NF"],
                "no_conta_5d": ["12345"],
                "area_depto": ["FIN"],
                "data_lancto": [pd.Timestamp("2024-01-01")],
                "mont_mi": [1234.5],
                "signal": [1],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "out.csv"
            ensembler._save_csv_brl(df, csv_path)
            csv_text = csv_path.read_text(encoding="utf-8")

        self.assertIn("id;", csv_text)
        self.assertIn("000123;", csv_text)
        self.assertNotIn("123,00", csv_text)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



