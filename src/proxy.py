from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
from urllib.parse import quote


DEFAULT_HOST = "proxy.inf.bndes.net"
DEFAULT_PORT = 8080
DEFAULT_NO_PROXY = "localhost,127.0.0.1"


def main() -> int:
	args = parse_args()
	user_id = args.user or input("User ID: ").strip()
	if not user_id:
		print("Erro: user vazio.")
		return 2

	password = args.password
	if password is None:
		password = getpass.getpass("Senha: ")
	if not password:
		print("Erro: senha vazia.")
		return 2

	proxy_url = _build_proxy_url(user_id, password, args.host, int(args.port))
	_apply_proxy_env(proxy_url, args.no_proxy)

	print(f"Proxy aplicado no processo atual: {_mask_proxy_url(proxy_url)}")
	print("Variaveis definidas: HTTP_PROXY, HTTPS_PROXY, NO_PROXY")

	if args.persist:
		_persist_windows_env(proxy_url, args.no_proxy)

	if args.run:
		print(f"Executando comando com proxy: {args.run}")
		completed = subprocess.run(args.run, shell=True, env=os.environ.copy())
		return int(completed.returncode)

	print(
		"Dica: para aproveitar o proxy neste mesmo fluxo, use --run. "
		"Exemplo: python src/proxy.py --run \"python src/analyze_ia.py\""
	)
	return 0


def configure_proxy(
	*,
	user_id: str,
	password: str,
	host: str = DEFAULT_HOST,
	port: int = DEFAULT_PORT,
	no_proxy: str = DEFAULT_NO_PROXY,
	persist: bool = False,
) -> str:
	proxy_url = _build_proxy_url(user_id, password, host, int(port))
	_apply_proxy_env(proxy_url, no_proxy)
	if persist:
		_persist_windows_env(proxy_url, no_proxy)
	return proxy_url


def configure_proxy_interactive(
	*,
	host: str = DEFAULT_HOST,
	port: int = DEFAULT_PORT,
	no_proxy: str = DEFAULT_NO_PROXY,
	persist: bool = False,
) -> str:
	user_id = input("User ID: ").strip()
	if not user_id:
		raise ValueError("User ID vazio.")
	password = getpass.getpass("Senha: ")
	if not password:
		raise ValueError("Senha vazia.")
	proxy_url = configure_proxy(
		user_id=user_id,
		password=password,
		host=host,
		port=port,
		no_proxy=no_proxy,
		persist=persist,
	)
	print(f"Proxy aplicado no processo atual: {_mask_proxy_url(proxy_url)}")
	print("Variaveis definidas: HTTP_PROXY, HTTPS_PROXY, NO_PROXY")
	return proxy_url


def _build_proxy_url(user_id: str, password: str, host: str, port: int) -> str:
	safe_user = quote(user_id, safe="")
	safe_pass = quote(password, safe="")
	return f"http://{safe_user}:{safe_pass}@{host}:{port}"


def _apply_proxy_env(proxy_url: str, no_proxy: str) -> None:
	for key in [
		"HTTP_PROXY",
		"HTTPS_PROXY",
		"ALL_PROXY",
		"http_proxy",
		"https_proxy",
		"all_proxy",
		"PROXY",
		"proxy",
	]:
		os.environ[key] = proxy_url
	os.environ["NO_PROXY"] = no_proxy
	os.environ["no_proxy"] = no_proxy


def _persist_windows_env(proxy_url: str, no_proxy: str) -> None:
	if os.name != "nt":
		print("Aviso: --persist foi solicitado, mas setx so esta disponivel no Windows.")
		return
	subprocess.run(["setx", "HTTP_PROXY", proxy_url], check=False, shell=True)
	subprocess.run(["setx", "HTTPS_PROXY", proxy_url], check=False, shell=True)
	subprocess.run(["setx", "NO_PROXY", no_proxy], check=False, shell=True)
	print("Variaveis persistidas com setx. Abra um novo terminal para aplicar.")


def _mask_proxy_url(proxy_url: str) -> str:
	if "@" not in proxy_url:
		return proxy_url
	prefix, suffix = proxy_url.split("@", 1)
	if "://" not in prefix:
		return f"***@{suffix}"
	scheme, creds = prefix.split("://", 1)
	user = creds.split(":", 1)[0] if ":" in creds else creds
	return f"{scheme}://{user}:***@{suffix}"


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Configura variaveis de proxy e opcionalmente executa um comando com esse ambiente."
	)
	parser.add_argument("--user", default=None, help="Usuario do proxy")
	parser.add_argument("--password", default=None, help="Senha do proxy (se omitida, solicita interativamente)")
	parser.add_argument("--host", default=DEFAULT_HOST, help=f"Host do proxy (padrao: {DEFAULT_HOST})")
	parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Porta do proxy (padrao: {DEFAULT_PORT})")
	parser.add_argument("--no-proxy", default=DEFAULT_NO_PROXY, help=f"NO_PROXY (padrao: {DEFAULT_NO_PROXY})")
	parser.add_argument("--persist", action="store_true", help="Persiste variaveis no Windows via setx")
	parser.add_argument(
		"--run",
		default=None,
		help='Comando para executar com o proxy aplicado no processo filho (ex.: --run "python analyze_ia.py")',
	)
	return parser.parse_args()


if __name__ == "__main__":
	raise SystemExit(main())