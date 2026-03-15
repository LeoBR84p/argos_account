import unittest
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import importlib.util
from types import ModuleType
from typing import Any

class TestTrainIsolationKernelEmbeddings(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_path = Path("unit_tests/tmp_train_ik").absolute()
        self.tmp_path.mkdir(parents=True, exist_ok=True)
        # Cria painel sintético
        df = pd.DataFrame({
            'conta': ['A', 'A', 'B', 'B', 'B', 'C', 'C', 'C', 'C', 'C'],
            'unidade': ['U1', 'U1', 'U2', 'U2', 'U2', 'U3', 'U3', 'U3', 'U3', 'U3'],
            'f1': np.random.rand(10),
            'f2': np.random.rand(10),
            'f3': np.random.rand(10),
        })
        self.df = df
        self.panel_path = self.tmp_path / 'painel_train.parquet'
        df.to_parquet(self.panel_path)
        # Monkeypatch paths
        self.paths_mod = self.tmp_path / 'paths.py'
        self.paths_mod.write_text(f"""
from pathlib import Path
MODELS_DIR = Path(r'{self.tmp_path}')
PANEL_TRAIN_PATH = Path(r'{self.panel_path}')
DICT_ACCOUNT_IK_PATH = MODELS_DIR / 'dict_account_ik.json'
DICT_UNIT_IK_PATH = MODELS_DIR / 'dict_unit_ik.json'
IK_META_PATH = MODELS_DIR / 'ik_meta.json'
""", encoding='utf-8')
        # Remove módulos do cache para garantir recarregamento correto
        for modname in ['src.paths', 'src.config']:
            if modname in sys.modules:
                del sys.modules[modname]
        # Importa paths como módulo dinâmico
        paths_spec = importlib.util.spec_from_file_location('src.paths', str(self.paths_mod))
        if paths_spec is None:
            raise RuntimeError('spec_from_file_location falhou para src.paths')
        paths_mod = importlib.util.module_from_spec(paths_spec)
        assert paths_spec.loader is not None
        paths_spec.loader.exec_module(paths_mod)  # type: ignore
        sys.modules['src.paths'] = paths_mod
        # Importa config como módulo dinâmico
        config_path = Path(__file__).parents[1] / 'src' / 'config.py'
        config_spec = importlib.util.spec_from_file_location('src.config', str(config_path))
        if config_spec is None:
            raise RuntimeError('spec_from_file_location falhou para src.config')
        config_mod = importlib.util.module_from_spec(config_spec)
        assert config_spec.loader is not None
        config_spec.loader.exec_module(config_mod)  # type: ignore
        sys.modules['src.config'] = config_mod

    def test_train_isolation_kernel_embeddings(self) -> None:
        # Importa e executa o script
        src_path = Path(__file__).parents[1] / 'src' / 'train_isolation_kernel_embeddings.py'
        dst_path = self.tmp_path / 'train_isolation_kernel_embeddings.py'
        dst_path.write_text(src_path.read_text(encoding='utf-8'), encoding='utf-8')
        sys.path.insert(0, str(self.tmp_path))
        try:
            spec = importlib.util.spec_from_file_location('train_isolation_kernel_embeddings', str(dst_path))
            if spec is None:
                raise RuntimeError('spec_from_file_location falhou para train_isolation_kernel_embeddings')
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)  # type: ignore
            if hasattr(mod, 'main'):
                mod.main()
            else:
                self.fail('main() não encontrado no script de treinamento')
        finally:
            if str(self.tmp_path) in sys.path:
                sys.path.remove(str(self.tmp_path))
        # Verifica arquivos
        dict_account = json.loads((self.tmp_path / 'dict_account_ik.json').read_text(encoding='utf-8'))
        dict_unit = json.loads((self.tmp_path / 'dict_unit_ik.json').read_text(encoding='utf-8'))
        meta = json.loads((self.tmp_path / 'ik_meta.json').read_text(encoding='utf-8'))
        self.assertIsInstance(dict_account, dict)
        self.assertIsInstance(dict_unit, dict)
        self.assertIn('ik_embedding_dim', meta)
        self.assertTrue(meta['unit_dict_available'])
        self.assertSetEqual(set(meta['accounts']), set(self.df['conta'].unique()))
        self.assertSetEqual(set(meta['units']), set(self.df['unidade'].unique()))

if __name__ == '__main__':
    unittest.main()
