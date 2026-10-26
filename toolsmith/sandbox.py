"""Docker-sandboxed tool execution.

Two isolation tiers, chosen by trust:

* compute (code_exec): the model writes the code, so it is UNTRUSTED.
  Fresh disposable container per call. No network, dropped caps, no-new-privileges,
  read-only rootfs, memory/pid/cpu ceilings. Isolation beats speed here.
* net (web_search / web_fetch): our fixed script runs; only a short string arg
  comes from the model. Trusted code, needs egress + speed -> a small pool of
  long-lived containers reused via exec. Recreated if one dies.

Uses the docker SDK (talks to the daemon socket directly) rather than shelling
out to the `docker` CLI.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import dataclass

from . import config

# docker is optional: training/eval boxes import this module (via tools.py) but
# never execute tools, so they need not have the docker pkg. The exception names
# still resolve for the except-clauses; docker.from_env() only runs when a tool
# actually executes (where docker IS present).
try:
    import docker
    from docker.errors import DockerException, NotFound
except ModuleNotFoundError:
    docker = None

    class DockerException(Exception):
        pass

    class NotFound(Exception):
        pass

_HARDENING = dict(
    cap_drop=["ALL"],
    security_opt=["no-new-privileges"],
    pids_limit=128,
    mem_limit=config.SANDBOX_MEM,
    nano_cpus=1_000_000_000,  # 1 CPU
)


@dataclass
class ToolResult:
    ok: bool
    output: str            # tool's stdout payload (JSON string or text)
    error: str = ""

    def as_content(self) -> str:
        """What gets fed back to the model as the tool message."""
        return self.output if self.ok else f"ERROR: {self.error}"


def _client() -> docker.DockerClient:
    try:
        c = docker.from_env()
        c.ping()
        return c
    except DockerException as e:
        raise RuntimeError(
            "Docker daemon not reachable. Start Docker and build images "
            "(scripts/build_images.sh)."
        ) from e


# --------------------------------------------------------------------------- #
# disposable tier: fresh container per call (untrusted code / shell)
# --------------------------------------------------------------------------- #
def _run_disposable(image, command, network, timeout, volumes=None) -> ToolResult:
    client = _client()
    try:
        container = client.containers.run(
            image, command=command, volumes=volumes or {},
            network_mode=network, read_only=True, detach=True,
            # writable ephemeral scratch: the model often writes scripts/temp files
            # (cat > /tmp/x.py). rootfs stays read-only; /tmp is RAM, capped, dropped.
            tmpfs={"/tmp": "size=128m,exec"}, **_HARDENING)
    except DockerException as e:
        return ToolResult(ok=False, output="", error=f"launch failed: {e}")
    try:
        res = container.wait(timeout=timeout)
        logs = container.logs(stdout=True, stderr=True).decode("utf-8", "replace")
        rc = res.get("StatusCode", 1)
        return ToolResult(ok=(rc == 0), output=logs, error="" if rc == 0 else logs)
    except Exception as e:  # timeout or daemon hiccup
        return ToolResult(ok=False, output="", error=f"execution: {e}")
    finally:
        try:
            container.remove(force=True)
        except NotFound:
            pass


def _host(p: str) -> str:
    """Translate an in-container path under DATA to its HOST path, so sibling
    sandbox bind-mounts (resolved by the host daemon) point at real files. No-op
    on bare metal (HOST_DATA unset)."""
    if config.HOST_DATA:
        return p.replace(str(config.DATA), config.HOST_DATA, 1)
    return p


def _repo_volume() -> dict:
    """Mount the sample repo read-only at /work/repo so code-search has real files."""
    import os
    repo = config.SANDBOX_REPO
    if repo and os.path.isdir(repo):
        return {_host(repo): {"bind": "/work/repo", "mode": "ro"}}
    return {}


def run_compute(code: str, timeout: int | None = None) -> ToolResult:
    """Run untrusted Python in a disposable, network-less container."""
    timeout = timeout or config.SANDBOX_TIMEOUT
    config.SANDBOX_SPOOL.mkdir(parents=True, exist_ok=True)
    src = config.SANDBOX_SPOOL / f"{uuid.uuid4().hex}.py"
    src.write_text(code)
    vols = {_host(str(src)): {"bind": "/work/main.py", "mode": "ro"}, **_repo_volume()}
    try:
        return _run_disposable(config.COMPUTE_IMAGE, ["python", "/work/main.py"], "none", timeout, volumes=vols)
    finally:
        src.unlink(missing_ok=True)


def run_shell(command: str, network: bool = False, timeout: int | None = None) -> ToolResult:
    """Run an untrusted shell command in a fresh disposable container.

    network=False -> compute image (rg/fd/jq/ast-grep/sqlite/pandoc), no network.
    network=True  -> net image (curl/gh/git/httpie), egress bridge.
    Fresh container each call: arbitrary shell is untrusted, isolation over speed.
    """
    timeout = timeout or config.SANDBOX_TIMEOUT
    image = config.NET_IMAGE if network else config.COMPUTE_IMAGE
    mode = "bridge" if network else "none"
    return _run_disposable(image, ["bash", "-lc", command], mode, timeout, volumes=_repo_volume())


# --------------------------------------------------------------------------- #
# net tier: pooled long-lived containers, dispatched via exec
# --------------------------------------------------------------------------- #
class NetPool:
    """Round-robin pool of egress-only containers running /app/run_tool.py.

    ponytail: round-robin, no per-container queue. If one call hogs a container
    others wait on it; add a proper worker queue only if throughput needs it.
    """

    def __init__(self, size: int | None = None):
        self.size = size or config.NET_POOL_SIZE
        self._client = _client()
        self._containers: list = []
        self._rr = 0
        self._lock = threading.Lock()

    def _spawn(self):
        # Forward the search-backend selection + its API key into the egress
        # container so web_search uses Brave/Tavily instead of the keyless
        # DuckDuckGo default. Only pass keys that are actually set.
        env = {k: os.environ[k] for k in
               ("TS_SEARCH_BACKEND", "BRAVE_API_KEY", "TAVILY_API_KEY")
               if os.environ.get(k)}
        return self._client.containers.run(
            config.NET_IMAGE,
            command=["sleep", "infinity"],
            detach=True,
            network_mode="bridge",  # egress; no host mounts, no inbound
            environment=env or None,
            **_HARDENING,
        )

    def __enter__(self):
        # Remove netbox containers orphaned by prior force-killed runs (their
        # __exit__ never ran). Single-run assumption: one trace-gen at a time.
        try:
            for c in self._client.containers.list(all=True, filters={"ancestor": config.NET_IMAGE}):
                c.remove(force=True)
        except DockerException:
            pass
        self._containers = [self._spawn() for _ in range(self.size)]
        return self

    def __exit__(self, *exc):
        for c in self._containers:
            try:
                c.remove(force=True)
            except NotFound:
                pass
        self._containers = []

    def _next(self):
        with self._lock:
            idx = self._rr % len(self._containers)
            self._rr += 1
            c = self._containers[idx]
            try:
                c.reload()
                alive = c.status == "running"
            except NotFound:
                # container vanished (reaped/removed out from under us) -> respawn.
                # long self-consistency runs make pool churn far more likely, so a
                # missing container must recover, not crash the whole eval.
                alive = False
            if not alive:  # died or gone -> replace
                try:
                    c.remove(force=True)
                except NotFound:
                    pass
                c = self._spawn()
                self._containers[idx] = c
            return c

    def call(self, tool: str, args: dict) -> ToolResult:
        """argv, not shell -> args are not interpolated into a command string."""
        c = self._next()
        try:
            rc, out = c.exec_run(
                ["python", "/app/run_tool.py", tool, json.dumps(args)],
                demux=False,
            )
            text = out.decode("utf-8", "replace") if out else ""
            return ToolResult(ok=(rc == 0), output=text, error="" if rc == 0 else text)
        except DockerException as e:
            return ToolResult(ok=False, output="", error=f"exec failed: {e}")
