from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import proxy


class TestBuildProxyUrl(unittest.TestCase):
    def test_basic_url_format(self):
        url = proxy._build_proxy_url("user", "pass", "proxy.host.net", 8080)
        self.assertEqual(url, "http://user:pass@proxy.host.net:8080")

    def test_special_chars_in_password_are_encoded(self):
        url = proxy._build_proxy_url("user", "p@ss#1", "host", 8080)
        self.assertNotIn("@", url.split("://")[1].split("@")[0])

    def test_special_chars_in_user_are_encoded(self):
        url = proxy._build_proxy_url("dom\\user", "pass", "host", 8080)
        self.assertNotIn("\\", url)

    def test_url_starts_with_http(self):
        url = proxy._build_proxy_url("u", "p", "host", 3128)
        self.assertTrue(url.startswith("http://"))


class TestMaskProxyUrl(unittest.TestCase):
    def test_password_replaced_with_asterisks(self):
        url = "http://user:supersecret@proxy.host.net:8080"
        masked = proxy._mask_proxy_url(url)
        self.assertNotIn("supersecret", masked)
        self.assertIn("***", masked)

    def test_user_preserved(self):
        url = "http://myuser:pass@proxy.net:8080"
        masked = proxy._mask_proxy_url(url)
        self.assertIn("myuser", masked)

    def test_no_at_sign_returned_as_is(self):
        url = "http://proxy.net:8080"
        self.assertEqual(proxy._mask_proxy_url(url), url)

    def test_no_scheme_returns_masked(self):
        url = "user:pass@host:8080"
        masked = proxy._mask_proxy_url(url)
        self.assertIn("***", masked)


class TestApplyProxyEnv(unittest.TestCase):
    def setUp(self):
        self._original_env = os.environ.copy()

    def tearDown(self):
        # Restaurar env original
        for key in list(os.environ.keys()):
            if key not in self._original_env:
                del os.environ[key]
        for key, val in self._original_env.items():
            os.environ[key] = val

    def test_sets_http_and_https_proxy(self):
        proxy._apply_proxy_env("http://u:p@host:8080", "localhost")
        self.assertEqual(os.environ["HTTP_PROXY"], "http://u:p@host:8080")
        self.assertEqual(os.environ["HTTPS_PROXY"], "http://u:p@host:8080")

    def test_sets_no_proxy(self):
        proxy._apply_proxy_env("http://u:p@host:8080", "127.0.0.1,localhost")
        self.assertEqual(os.environ["NO_PROXY"], "127.0.0.1,localhost")

    def test_sets_lowercase_variants(self):
        proxy._apply_proxy_env("http://u:p@host:8080", "localhost")
        self.assertEqual(os.environ.get("http_proxy"), "http://u:p@host:8080")
        self.assertEqual(os.environ.get("https_proxy"), "http://u:p@host:8080")


class TestConfigureProxy(unittest.TestCase):
    def setUp(self):
        self._original_env = os.environ.copy()

    def tearDown(self):
        for key in list(os.environ.keys()):
            if key not in self._original_env:
                del os.environ[key]
        for key, val in self._original_env.items():
            os.environ[key] = val

    def test_returns_proxy_url(self):
        url = proxy.configure_proxy(user_id="user", password="pass")
        self.assertIn("user", url)
        self.assertTrue(url.startswith("http://"))

    def test_applies_env_variables(self):
        proxy.configure_proxy(user_id="u", password="p")
        self.assertIn("HTTP_PROXY", os.environ)

    def test_custom_host_and_port(self):
        url = proxy.configure_proxy(user_id="u", password="p", host="myproxy.net", port=3128)
        self.assertIn("myproxy.net", url)
        self.assertIn("3128", url)


class TestConfigureProxyInteractive(unittest.TestCase):
    def setUp(self):
        self._original_env = os.environ.copy()

    def tearDown(self):
        for key in list(os.environ.keys()):
            if key not in self._original_env:
                del os.environ[key]
        for key, val in self._original_env.items():
            os.environ[key] = val

    def test_returns_proxy_url(self):
        with (
            patch("builtins.input", return_value="myuser"),
            patch("proxy.getpass.getpass", return_value="mypass"),
        ):
            url = proxy.configure_proxy_interactive()
        self.assertIn("myuser", url)
        self.assertTrue(url.startswith("http://"))

    def test_raises_on_empty_user(self):
        with (
            patch("builtins.input", return_value=""),
            patch("proxy.getpass.getpass", return_value="pass"),
        ):
            with self.assertRaises(ValueError):
                proxy.configure_proxy_interactive()

    def test_raises_on_empty_password(self):
        with (
            patch("builtins.input", return_value="user"),
            patch("proxy.getpass.getpass", return_value=""),
        ):
            with self.assertRaises(ValueError):
                proxy.configure_proxy_interactive()

    def test_sets_env_variables(self):
        with (
            patch("builtins.input", return_value="u"),
            patch("proxy.getpass.getpass", return_value="p"),
        ):
            proxy.configure_proxy_interactive()
        self.assertIn("HTTP_PROXY", os.environ)


class TestPersistWindowsEnv(unittest.TestCase):
    def test_non_windows_prints_warning_and_returns(self):
        with patch("proxy.os.name", "posix"), patch("proxy.subprocess.run") as run_mock, patch("builtins.print") as print_mock:
            proxy._persist_windows_env("host", 8080, "localhost")
        run_mock.assert_not_called()
        self.assertIn("so esta disponivel no Windows", print_mock.call_args.args[0])

    def test_windows_runs_setx_without_credentials_or_shell(self):
        with (
            patch("proxy.os.name", "nt"),
            patch("proxy.subprocess.run") as run_mock,
        ):
            proxy._persist_windows_env("host", 8080, "localhost")
        self.assertEqual(run_mock.call_count, 3)
        for call in run_mock.call_args_list:
            argv = call.args[0]
            self.assertIsInstance(argv, list)
            self.assertEqual(argv[0], "setx")
            self.assertNotIn("@", " ".join(argv))
            self.assertFalse(call.kwargs.get("shell", False))
        self.assertEqual(run_mock.call_args_list[0].args[0], ["setx", "HTTP_PROXY", "http://host:8080"])


class TestParseArgs(unittest.TestCase):
    def test_defaults(self):
        with patch("sys.argv", ["proxy.py"]):
            args = proxy.parse_args()
        self.assertIsNone(args.user)
        self.assertIsNone(args.password)
        self.assertEqual(args.host, proxy.DEFAULT_HOST)
        self.assertEqual(args.port, proxy.DEFAULT_PORT)
        self.assertFalse(args.persist)
        self.assertIsNone(args.run)

    def test_custom_user_and_host(self):
        with patch("sys.argv", ["proxy.py", "--user", "myuser", "--host", "proxy.example.com"]):
            args = proxy.parse_args()
        self.assertEqual(args.user, "myuser")
        self.assertEqual(args.host, "proxy.example.com")

    def test_persist_flag(self):
        with patch("sys.argv", ["proxy.py", "--persist"]):
            args = proxy.parse_args()
        self.assertTrue(args.persist)

    def test_run_flag(self):
        with patch("sys.argv", ["proxy.py", "--run", "python script.py"]):
            args = proxy.parse_args()
        self.assertEqual(args.run, "python script.py")


class TestMain(unittest.TestCase):
    def setUp(self):
        self._original_env = os.environ.copy()

    def tearDown(self):
        for key in list(os.environ.keys()):
            if key not in self._original_env:
                del os.environ[key]
        for key, val in self._original_env.items():
            os.environ[key] = val

    def test_main_with_explicit_user_password(self):
        with patch("proxy.parse_args") as mock_parse:
            args = MagicMock()
            args.user = "myuser"
            args.password = "mypass"
            args.host = proxy.DEFAULT_HOST
            args.port = proxy.DEFAULT_PORT
            args.no_proxy = proxy.DEFAULT_NO_PROXY
            args.persist = False
            args.run = None
            mock_parse.return_value = args
            result = proxy.main()
        self.assertEqual(result, 0)

    def test_main_returns_two_on_empty_user(self):
        with patch("proxy.parse_args") as mock_parse:
            args = MagicMock()
            args.user = ""
            args.password = "pass"
            args.host = proxy.DEFAULT_HOST
            args.port = proxy.DEFAULT_PORT
            args.no_proxy = proxy.DEFAULT_NO_PROXY
            args.persist = False
            args.run = None
            mock_parse.return_value = args
            with patch("builtins.input", return_value=""):
                result = proxy.main()
        self.assertEqual(result, 2)

    def test_main_with_run_command(self):
        with (
            patch("proxy.parse_args") as mock_parse,
            patch("proxy.subprocess.run") as run_mock,
        ):
            args = MagicMock()
            args.user = "u"
            args.password = "p"
            args.host = proxy.DEFAULT_HOST
            args.port = proxy.DEFAULT_PORT
            args.no_proxy = proxy.DEFAULT_NO_PROXY
            args.persist = False
            args.run = "python myscript.py"
            mock_parse.return_value = args
            run_mock.return_value = MagicMock(returncode=0)
            result = proxy.main()
        self.assertEqual(result, 0)

    def test_main_with_none_password_prompts_getpass(self):
        """Covers the path where password is None and getpass is called."""
        with (
            patch("proxy.parse_args") as mock_parse,
            patch("proxy.getpass.getpass", return_value="secret"),
        ):
            args = MagicMock()
            args.user = "u"
            args.password = None
            args.host = proxy.DEFAULT_HOST
            args.port = proxy.DEFAULT_PORT
            args.no_proxy = proxy.DEFAULT_NO_PROXY
            args.persist = False
            args.run = None
            mock_parse.return_value = args
            result = proxy.main()
        self.assertEqual(result, 0)

    def test_main_returns_two_on_empty_password(self):
        """Covers the path where password is empty after prompting."""
        with (
            patch("proxy.parse_args") as mock_parse,
            patch("proxy.getpass.getpass", return_value=""),
        ):
            args = MagicMock()
            args.user = "u"
            args.password = None
            args.host = proxy.DEFAULT_HOST
            args.port = proxy.DEFAULT_PORT
            args.no_proxy = proxy.DEFAULT_NO_PROXY
            args.persist = False
            args.run = None
            mock_parse.return_value = args
            result = proxy.main()
        self.assertEqual(result, 2)

    def test_main_with_persist_true(self):
        """Covers the args.persist branch in main()."""
        with (
            patch("proxy.parse_args") as mock_parse,
            patch("proxy._persist_windows_env"),
        ):
            args = MagicMock()
            args.user = "u"
            args.password = "p"
            args.host = proxy.DEFAULT_HOST
            args.port = proxy.DEFAULT_PORT
            args.no_proxy = proxy.DEFAULT_NO_PROXY
            args.persist = True
            args.run = None
            mock_parse.return_value = args
            result = proxy.main()
        self.assertEqual(result, 0)



class TestProxySecurity(unittest.TestCase):
    def _args(self, **kw):
        args = MagicMock()
        args.user = kw.get("user", "u")
        args.password = kw.get("password", None)
        args.host = "host"
        args.port = 8080
        args.no_proxy = "localhost"
        args.persist = False
        args.run = kw.get("run", None)
        return args

    def test_run_executes_without_shell_and_credentials_only_in_child(self):
        before = dict(os.environ)
        with (
            patch("proxy.parse_args", return_value=self._args(run='python "my script.py" --x 1')),
            patch.dict(os.environ, {"PROXY_PASSWORD": "s3cret"}, clear=False),
            patch("proxy.subprocess.run", return_value=MagicMock(returncode=7)) as run_mock,
        ):
            env_during = dict(os.environ)
            rc = proxy.main()
        self.assertEqual(rc, 7)
        call = run_mock.call_args
        self.assertEqual(call.args[0], [sys.executable, "my script.py", "--x", "1"])
        self.assertFalse(call.kwargs["shell"])
        child_env = call.kwargs["env"]
        self.assertEqual(child_env["HTTPS_PROXY"], "http://u:s3cret@host:8080")
        self.assertNotIn("PROXY_PASSWORD", child_env)
        # O processo atual nao recebe as credenciais.
        self.assertEqual(os.environ.get("HTTPS_PROXY"), before.get("HTTPS_PROXY"))
        self.assertEqual(env_during.get("HTTPS_PROXY"), before.get("HTTPS_PROXY"))

    def test_password_from_env_skips_prompt(self):
        with (
            patch.dict(os.environ, {"PROXY_PASSWORD": "fromenv"}, clear=False),
            patch("proxy.getpass.getpass") as gp,
        ):
            self.assertEqual(proxy._resolve_password(None), "fromenv")
        gp.assert_not_called()

    def test_cli_password_is_deprecated_with_warning(self):
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(proxy._resolve_password("cli"), "cli")
        self.assertIn("--password esta deprecado", err.getvalue())

    def test_split_command_posix_and_windows(self):
        with patch("proxy.os.name", "posix"):
            self.assertEqual(proxy._split_command('python src/analyze_ia.py --k 3'), ["python", "src/analyze_ia.py", "--k", "3"])
        with patch("proxy.os.name", "nt"):
            self.assertEqual(
                proxy._split_command(r'"C:\Program Files\Python\python.exe" src\analyze_ia.py'),
                [r"C:\Program Files\Python\python.exe", r"src\analyze_ia.py"],
            )

    def test_readme_command_still_works(self):
        with (
            patch("proxy.parse_args", return_value=self._args(run="python src/analyze_ia.py")),
            patch.dict(os.environ, {"PROXY_PASSWORD": "p"}, clear=False),
            patch("proxy.subprocess.run", return_value=MagicMock(returncode=0)) as run_mock,
        ):
            self.assertEqual(proxy.main(), 0)
        self.assertEqual(run_mock.call_args.args[0], [sys.executable, "src/analyze_ia.py"])



class TestResolveExecutable(unittest.TestCase):
    """Sem shell, o Windows achava o python do sistema (sem boto3) em vez do python do venv."""

    def test_python_resolves_to_current_interpreter(self):
        for name in ("python", "python.exe", "PYTHON", "py", "python3"):
            self.assertEqual(proxy._resolve_executable([name, "src/analyze_ia.py", "--limit", "5"]),
                             [sys.executable, "src/analyze_ia.py", "--limit", "5"])

    def test_explicit_python_path_is_kept(self):
        cmd = [os.path.join("C:", "outro", "python.exe"), "x.py"]
        with patch("proxy.shutil.which", return_value=None):
            self.assertEqual(proxy._resolve_executable(cmd), cmd)

    def test_other_commands_resolved_on_path(self):
        with patch("proxy.shutil.which", return_value="/usr/bin/aws") as which:
            self.assertEqual(proxy._resolve_executable(["aws", "s3", "ls"]), ["/usr/bin/aws", "s3", "ls"])
        which.assert_called_once_with("aws")

    def test_main_runs_with_current_interpreter(self):
        with patch("proxy.parse_args") as mock_parse, patch("proxy.subprocess.run") as run_mock:
            args = MagicMock(user="u", password="p", host=proxy.DEFAULT_HOST, port=proxy.DEFAULT_PORT,
                             no_proxy=proxy.DEFAULT_NO_PROXY, persist=False, run="python src/analyze_ia.py")
            mock_parse.return_value = args
            run_mock.return_value = MagicMock(returncode=0)
            with redirect_stderr(io.StringIO()):
                self.assertEqual(proxy.main(), 0)
        self.assertEqual(run_mock.call_args.args[0][0], sys.executable)
        self.assertFalse(run_mock.call_args.kwargs.get("shell"))


if __name__ == "__main__":
    from helpers import run_logged_unittest_main
    run_logged_unittest_main()
