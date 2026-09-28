"""Configura o proxy corporativo (HTTP_PROXY/HTTPS_PROXY/NO_PROXY) e executa um comando com ele.

Seguranca:
- senha lida de PROXY_PASSWORD ou via getpass (nao ecoa); `--password` na linha de comando fica visivel
  no historico do shell e na lista de processos: aceito so por compatibilidade, com aviso (deprecado);
- o comando de `--run` e executado SEM shell (shlex.split; no Windows com posix=False) e as credenciais
  vao apenas para o ambiente desse processo filho (o ambiente do processo atual nao e alterado);
- `--persist` (Windows, setx) grava so host:porta SEM usuario/senha e NO_PROXY: a senha nunca e persistida.

Uso:
    python src/proxy.py --run "python src/analyze_ia.py"
    PROXY_USER=usuario PROXY_PASSWORD=... python src/proxy.py --run "python src/analyze_ia.py"

configure_proxy()/configure_proxy_interactive() aplicam o proxy no processo ATUAL (uso por import, ex.:
analyze_ia.py, que chama o Bedrock no proprio processo).
"""
from __future__ import annotations

import argparse
import getpass
import os
import shlex
import shutil
import subprocess
import sys
from urllib.parse import quote


DEFAULT_HOST = "proxy.inf.bndes.net"
DEFAULT_PORT = 8080
DEFAULT_NO_PROXY = "localhost,127.0.0.1"
PROXY_ENV_KEYS = (
	"HTTP_PROXY",
	"HTTPS_PROXY",
	"ALL_PROXY",
	"http_proxy",
	"https_proxy",
	"all_proxy",
	"PROXY",
	"proxy",
)
PASSWORD_ENV = "PROXY_PASSWORD"
USER_ENV = "PROXY_USER"


def main() -> int:
	args = parse_args()
	user_id = (args.user or os.environ.get(USER_ENV, "").strip() or input("User ID: ").strip())
	if not user_id:
		print("Erro: user vazio.", file=sys.stderr)
		return 2

	password = _resolve_password(args.password)
	if not password:
		print("Erro: senha vazia.", file=sys.stderr)
		return 2

	proxy_url = _build_proxy_url(user_id, password, args.host, int(args.port))

	if args.persist:
		_persist_windows_env(args.host, int(args.port), args.no_proxy)

	if args.run:
		try:
			cmd = _split_command(args.run)
		except ValueError as exc:
			print(f"Erro: comando --run invalido ({exc}).", file=sys.stderr)
			return 2
		if not cmd:
			print("Erro: comando --run vazio.", file=sys.stderr)
			return 2
		cmd = _resolve_executable(cmd)
		print(f"Executando com proxy {_mask_proxy_url(proxy_url)}: {cmd}")
		completed = subprocess.run(cmd, shell=False, env=_child_env(proxy_url, args.no_proxy))
		return int(completed.returncode)

	print(f"Proxy validado: {_mask_proxy_url(proxy_url)} (nada foi aplicado: as credenciais nao saem deste processo).")
	print(
		"Use --run para executar o comando com o proxy. "
		'Exemplo: python src/proxy.py --run "python src/analyze_ia.py"'
	)
	return 0


def _resolve_password(cli_password: str | None) -> str:
	if cli_password is not None:
		print(
			"AVISO: --password esta deprecado (a senha fica no historico do shell e na lista de processos); "
			f"use a variavel {PASSWORD_ENV} ou o prompt.",
			file=sys.stderr,
		)
		return cli_password
	env_password = os.environ.get(PASSWORD_ENV, "")
	if env_password:
		return env_password
	return getpass.getpass("Senha: ")


def _split_command(command: str) -> list[str]:
	"""Divide o comando sem shell. No Windows (posix=False) remove as aspas que envolvem cada token."""
	posix = os.name != "nt"
	tokens = shlex.split(command, posix=posix)
	if not posix:
		tokens = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in {'"', "'"} else t for t in tokens]
	return tokens


_PYTHON_NAMES = {"python", "python.exe", "python3", "python3.exe", "py", "py.exe"}


def _resolve_executable(cmd: list[str]) -> list[str]:
	"""Resolve o executavel como o shell faria.

	Sem shell, o CreateProcess do Windows procura primeiro na pasta do Python base (o launcher do venv), e nao
	no PATH do venv ativo: `python` abria o interpretador do sistema (sem as dependencias, ex.: boto3).
	`python`/`py` -> o mesmo interpretador deste processo (sys.executable); demais -> shutil.which no PATH.
	"""
	head = cmd[0]
	if os.path.basename(head).lower() in _PYTHON_NAMES and os.path.dirname(head) == "":
		return [sys.executable, *cmd[1:]]
	resolved = shutil.which(head)
	return [resolved, *cmd[1:]] if resolved else cmd


def _proxy_env_values(proxy_url: str, no_proxy: str) -> dict[str, str]:
	values = {key: proxy_url for key in PROXY_ENV_KEYS}
	values["NO_PROXY"] = no_proxy
	values["no_proxy"] = no_proxy
	return values


def _child_env(proxy_url: str, no_proxy: str) -> dict[str, str]:
	"""Ambiente do processo filho de --run: copia do atual + proxy com credenciais (so no filho)."""
	env = dict(os.environ)
	env.update(_proxy_env_values(proxy_url, no_proxy))
	env.pop(PASSWORD_ENV, None)
	return env


def configure_proxy(
	*,
	user_id: str,
	password: str,
	host: str = DEFAULT_HOST,
	port: int = DEFAULT_PORT,
	no_proxy: str = DEFAULT_NO_PROXY,
	persist: bool = False,
) -> str:
	"""Aplica o proxy no processo ATUAL (quem importa e faz as chamadas HTTP, ex.: analyze_ia)."""
	proxy_url = _build_proxy_url(user_id, password, host, int(port))
	_apply_proxy_env(proxy_url, no_proxy)
	if persist:
		_persist_windows_env(host, int(port), no_proxy)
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
	os.environ.update(_proxy_env_values(proxy_url, no_proxy))


def _persist_windows_env(host: str, port: int, no_proxy: str) -> None:
	"""setx (Windows) de host:porta SEM credenciais e NO_PROXY; a senha nunca e gravada no registro."""
	if os.name != "nt":
		print("Aviso: --persist foi solicitado, mas setx so esta disponivel no Windows.")
		return
	public_url = f"http://{host}:{int(port)}"
	for key, value in (("HTTP_PROXY", public_url), ("HTTPS_PROXY", public_url), ("NO_PROXY", no_proxy)):
		subprocess.run(["setx", key, value], check=False)
	print(
		f"Persistido com setx (sem credenciais): HTTP_PROXY/HTTPS_PROXY={public_url}, NO_PROXY={no_proxy}. "
		"Usuario/senha nao sao gravados; use --run ou PROXY_USER/PROXY_PASSWORD na sessao. Abra um novo terminal."
	)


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
		description="Executa um comando com as variaveis de proxy (credenciais so no processo filho)."
	)
	parser.add_argument("--user", default=None, help=f"Usuario do proxy (padrao: ${USER_ENV} ou prompt)")
	parser.add_argument(
		"--password",
		default=None,
		help=f"DEPRECADO (fica visivel no historico/lista de processos). Use ${PASSWORD_ENV} ou o prompt.",
	)
	parser.add_argument("--host", default=DEFAULT_HOST, help=f"Host do proxy (padrao: {DEFAULT_HOST})")
	parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Porta do proxy (padrao: {DEFAULT_PORT})")
	parser.add_argument("--no-proxy", default=DEFAULT_NO_PROXY, help=f"NO_PROXY (padrao: {DEFAULT_NO_PROXY})")
	parser.add_argument("--persist", action="store_true", help="Persiste host:porta (sem credenciais) e NO_PROXY no Windows via setx")
	parser.add_argument(
		"--run",
		default=None,
		help='Comando executado (sem shell) com o proxy no ambiente do processo filho (ex.: --run "python src/analyze_ia.py")',
	)
	return parser.parse_args()


if __name__ == "__main__":
	raise SystemExit(main())
