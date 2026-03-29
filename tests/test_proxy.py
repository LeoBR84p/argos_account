from __future__ import annotations

import os
import sys
import unittest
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
        with patch("proxy.os.name", "posix"):
            # Should not raise, just print warning
            proxy._persist_windows_env("http://u:p@host:8080", "localhost")

    def test_windows_runs_setx(self):
        with (
            patch("proxy.os.name", "nt"),
            patch("proxy.subprocess.run") as run_mock,
        ):
            proxy._persist_windows_env("http://u:p@host:8080", "localhost")
        self.assertGreaterEqual(run_mock.call_count, 3)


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


if __name__ == "__main__":
    from helpers import run_logged_unittest_main
    run_logged_unittest_main()
