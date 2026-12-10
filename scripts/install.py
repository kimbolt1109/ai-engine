r"""Build the engine's MCP server, verify it over stdio, and print how to connect it.

Usage:
  python scripts/install.py                 # build in release mode, verify, print settings
  python scripts/install.py --vision        # also build the CPU camera (adds sensor_capture)
  python scripts/install.py --binary PATH   # skip the build, verify an existing engine-server
  python scripts/install.py --prebuilt      # no Rust needed: download the release binary, verify it

Needs a Rust toolchain (https://rustup.rs) unless --binary or --prebuilt is given.
--prebuilt picks the asset for this machine (Linux x86_64/aarch64, Windows x86_64,
macOS Apple Silicon), checks its SHA-256, and installs engine-server into
--install-dir (default: ~/.local/bin, or %LOCALAPPDATA%\ai-engine\bin on Windows).
Standard library only. The check drives the server exactly as an MCP host does:
`initialize`, `tools/list`, then two identical `env_create` + `env_step` runs
that must end on the same world hash (the engine is bit-deterministic).

Exit codes: 0 installed and verified, 2 cargo not found, 3 build failed,
4 verification failed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import queue
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parent.parent
SERVER_NAME = "ai-engine"
RELEASES = "https://github.com/kimbolt1109/ai-engine/releases"
# (system, machine) -> Rust target triple of a published asset. Keep in sync with
# the build matrix in .github/workflows/release.yml.
PREBUILT_TARGETS = {
    ("Linux", "x86_64"): "x86_64-unknown-linux-gnu",
    ("Linux", "aarch64"): "aarch64-unknown-linux-gnu",
    ("Windows", "amd64"): "x86_64-pc-windows-msvc",
    ("Darwin", "arm64"): "aarch64-apple-darwin",
}
REQUIRED_TOOLS = {
    "engine_info", "env_create", "env_step", "env_close", "world_describe",
    "search_rollout", "snapshot_create", "snapshot_fork", "trace_export", "trace_verify",
}
TIMEOUT_SECONDS = 60


def fail(code: int, message: str) -> NoReturn:
    print(f"\nERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def target_directory() -> Path:
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        fail(3, f"`cargo metadata` failed:\n{out.stderr.strip()}")
    return Path(json.loads(out.stdout)["target_directory"])


def build(vision: bool) -> Path:
    if shutil.which("cargo") is None:
        fail(2, "`cargo` was not found on PATH. Install Rust from https://rustup.rs and re-run.")
    command = ["cargo", "build", "--release", "--locked", "-p", "engine-protocol", "--bin", "engine-server"]
    if vision:
        command += ["--features", "vision-cpu"]
    print("$ " + " ".join(command), flush=True)
    if subprocess.run(command, cwd=ROOT).returncode != 0:
        fail(3, "the release build failed (the output above says why).")
    exe = target_directory() / "release" / ("engine-server.exe" if os.name == "nt" else "engine-server")
    if not exe.is_file():
        fail(3, f"the build succeeded but {exe} does not exist.")
    return exe


class Client:
    """A minimal MCP stdio client: newline-delimited JSON-RPC, replies read on a thread."""

    def __init__(self, exe: Path) -> None:
        self.proc = subprocess.Popen(
            [str(exe.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0,
        )
        self.replies: "queue.Queue[bytes]" = queue.Queue()
        self.next_id = 0
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in iter(self.proc.stdout.readline, b""):
            self.replies.put(line)

    def _send(self, message: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        message: dict = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)
        reply = None
        for _ in range(TIMEOUT_SECONDS * 4):
            try:
                line = self.replies.get(timeout=0.25)
                try:
                    reply = json.loads(line)
                except ValueError:
                    fail(4, f"this program is not the engine server: it printed {line[:80]!r} instead of JSON-RPC.")
                break
            except queue.Empty:
                if self.proc.poll() is not None and self.replies.empty():
                    fail(4, f"the server exited with code {self.proc.returncode} before answering `{method}`.")
        if reply is None:
            fail(4, f"no reply to `{method}` within {TIMEOUT_SECONDS}s.")
        if "error" in reply:
            fail(4, f"`{method}` returned an error: {json.dumps(reply['error'])}")
        return reply["result"]

    def notify(self, method: str) -> None:
        self._send({"jsonrpc": "2.0", "method": method})

    def call(self, tool: str, arguments: dict) -> dict:
        result = self.request("tools/call", {"name": tool, "arguments": arguments})
        if result.get("isError"):
            fail(4, f"tool `{tool}` failed: {json.dumps(result.get('content'))[:300]}")
        return result["structuredContent"]

    def close(self) -> None:
        try:
            self.proc.kill()
        except OSError:
            pass


def one_run(client: Client) -> tuple[str, str]:
    """env_create + env_step; returns (hash at tick 0, hash after 10 ticks)."""
    created = client.call("env_create", {"env_type": "physics_arena_3d", "seed": 42})
    stepped = client.call("env_step", {"env_id": created["env_id"], "action": [0.5, 0.0, 0.1], "ticks": 10})
    if stepped["tick"] != 10:
        fail(4, f"expected tick 10 after stepping 10 ticks, got {stepped['tick']}.")
    client.call("env_close", {"env_id": created["env_id"]})
    return created["world_hash"], stepped["world_hash"]


def verify(exe: Path) -> dict:
    client = Client(exe)
    try:
        init = client.request("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "install.py", "version": "1"},
        })
        if init["serverInfo"]["name"] != SERVER_NAME:
            fail(4, f"unexpected server name {init['serverInfo']['name']!r}.")
        client.notify("notifications/initialized")
        tools = {tool["name"] for tool in client.request("tools/list", {})["tools"]}
        missing = sorted(REQUIRED_TOOLS - tools)
        if missing:
            fail(4, f"tools/list is missing {missing}.")
        first, second = one_run(client), one_run(client)
        if first != second:
            fail(4, f"two identical runs disagree: {first} vs {second} (determinism broken).")
        return {"protocol": init["protocolVersion"], "tools": len(tools), "hash": first[1]}
    finally:
        client.close()


def detect_target() -> tuple[str, str]:
    """(Rust target triple, archive extension) of the published asset for this machine."""
    system, machine = platform.system(), platform.machine()
    target = PREBUILT_TARGETS.get((system, machine.lower() if system == "Windows" else machine))
    if target is None:
        supported = ", ".join(sorted(PREBUILT_TARGETS.values()))
        fail(3, f"no prebuilt binary for {system} {machine} (published: {supported}). "
                "Build from source instead: python scripts/install.py")
    return target, (".zip" if "windows" in target else ".tar.gz")


def default_install_dir() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "ai-engine" / "bin"
    return Path.home() / ".local" / "bin"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "ai-engine-install"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            fail(3, f"{url} does not exist (HTTP 404). No release has been published for this platform "
                    "yet; build from source with: python scripts/install.py")
        fail(3, f"downloading {url} failed: HTTP {error.code}")
    except (urllib.error.URLError, OSError) as error:
        fail(3, f"downloading {url} failed: {error}")


def install_prebuilt(base_url: str, install_dir: Path) -> Path:
    """Download this machine's release asset, check its SHA-256, install the one binary."""
    target, extension = detect_target()
    asset = f"engine-server-{target}{extension}"
    print(f"downloading {base_url}/{asset}", flush=True)
    archive = fetch(f"{base_url}/{asset}")
    expected = fetch(f"{base_url}/{asset}.sha256").decode("utf-8").split()[0].lower()
    actual = hashlib.sha256(archive).hexdigest()
    if actual != expected:
        fail(3, f"SHA-256 mismatch for {asset}: expected {expected}, got {actual}. Nothing was installed.")
    name = "engine-server.exe" if "windows" in target else "engine-server"
    try:  # read exactly one named member; never extract a whole archive
        if extension == ".zip":
            with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
                data = bundle.read(name)
        else:
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
                member = bundle.extractfile(name)
                data = member.read() if member is not None else b""
    except KeyError:
        data = b""
    if not data:
        fail(3, f"{asset} does not contain {name}.")
    install_dir.mkdir(parents=True, exist_ok=True)
    exe = install_dir / name
    exe.write_bytes(data)
    if os.name != "nt":
        exe.chmod(0o755)
    print(f"installed {exe} (sha256 {actual[:16]}...)", flush=True)
    return exe


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--vision", action="store_true", help="build with the CPU camera (sensor_capture)")
    parser.add_argument("--binary", type=Path, help="verify this engine-server instead of building")
    parser.add_argument("--prebuilt", action="store_true", help="download the release binary instead of building")
    parser.add_argument("--version", help="release tag for --prebuilt, e.g. v0.1.0 (default: the latest release)")
    parser.add_argument("--install-dir", type=Path, help="where --prebuilt puts engine-server")
    parser.add_argument("--base-url", help=argparse.SUPPRESS)  # tests: serve the assets from elsewhere
    args = parser.parse_args()
    if args.prebuilt and (args.binary or args.vision):
        fail(3, "--prebuilt cannot be combined with --binary or --vision (prebuilt binaries are the default build).")
    if args.prebuilt:
        base = args.base_url or (f"{RELEASES}/download/{args.version}" if args.version else f"{RELEASES}/latest/download")
        exe = install_prebuilt(base.rstrip("/"), args.install_dir or default_install_dir())
    else:
        exe = args.binary.resolve() if args.binary else build(args.vision)
    if not exe.is_file():
        fail(3, f"{exe} is not a file.")
    summary = verify(exe)
    exe = exe.resolve()
    print(f"\nVERIFIED: {exe}")
    print(f"  MCP protocol {summary['protocol']}, {summary['tools']} tools, "
          f"two identical runs ended on world hash {summary['hash'][:16]}...")
    quoted = subprocess.list2cmdline([str(exe)]) if os.name == "nt" else shlex.quote(str(exe))
    print("\nConnect it (stdio, no arguments):")
    print(f"  Claude Code : claude mcp add {SERVER_NAME} -- {quoted}")
    print("  JSON config : " + json.dumps({"mcpServers": {SERVER_NAME: {"command": str(exe), "args": []}}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
