"""Regression tests for the multilingual HTTP worker.

Run locally:
    ~/miniconda3/envs/kin/bin/python -m pytest tests/test_multilingual_worker.py -q
"""

from __future__ import annotations

import asyncio
import http.server
import importlib.util
import io
import json
import os
import sys
import threading
import time
import urllib.error

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MULTILINGUAL = os.path.join(ROOT, "multilingual")


def _load(name: str, filename: str):
    path = os.path.join(MULTILINGUAL, filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def server():
    old_token = os.environ.get("LIPREAD_ML_API_TOKEN")
    os.environ["LIPREAD_ML_API_TOKEN"] = "test-token"
    if MULTILINGUAL not in sys.path:
        sys.path.insert(0, MULTILINGUAL)
    try:
        mod = _load("multilingual_server_under_test", "server.py")
    finally:
        if old_token is None:
            os.environ.pop("LIPREAD_ML_API_TOKEN", None)
        else:
            os.environ["LIPREAD_ML_API_TOKEN"] = old_token
    yield mod
    sys.modules.pop("multilingual_server_under_test", None)
    # handler may be imported as a top-level module by server.py
    sys.modules.pop("handler", None)


@pytest.fixture()
def handler():
    if MULTILINGUAL not in sys.path:
        sys.path.insert(0, MULTILINGUAL)
    mod = _load("multilingual_handler_under_test", "handler.py")
    yield mod
    sys.modules.pop("multilingual_handler_under_test", None)


# ── server: webhook delivery ─────────────────────────────────────────────────


class _WebhookServer:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.posts = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(n)
                outer.posts.append(body)
                code = outer.statuses.pop(0) if outer.statuses else 200
                self.send_response(code)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/hook"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_webhook_retries_transient_failures_then_delivers(server, monkeypatch):
    monkeypatch.setattr(server, "WEBHOOK_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(server, "WEBHOOK_BACKOFF_S", 0.01)
    monkeypatch.setattr(server, "WEBHOOK_TIMEOUT_S", 2)
    hook = _WebhookServer([503, 500, 200])
    try:
        payload = {"id": "ml-abc", "status": "COMPLETED", "output": {}}
        ok = asyncio.run(server._send_webhook(hook.url, payload, job_id="ml-abc"))
    finally:
        hook.close()
    assert ok is True
    assert len(hook.posts) == 3
    assert json.loads(hook.posts[-1]) == payload


def test_webhook_does_not_retry_permanent_4xx(server, monkeypatch):
    monkeypatch.setattr(server, "WEBHOOK_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(server, "WEBHOOK_BACKOFF_S", 0.01)
    monkeypatch.setattr(server, "WEBHOOK_TIMEOUT_S", 2)
    hook = _WebhookServer([400, 200])
    try:
        ok = asyncio.run(server._send_webhook(hook.url, {"id": "ml-x"}, job_id="ml-x"))
    finally:
        hook.close()
    assert ok is False
    assert len(hook.posts) == 1


def test_webhook_failure_logs_job_attempt_and_exception_type(server, monkeypatch, capsys):
    monkeypatch.setattr(server, "WEBHOOK_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(server, "WEBHOOK_BACKOFF_S", 0.01)
    monkeypatch.setattr(server, "WEBHOOK_TIMEOUT_S", 1)
    # Bind and close a socket so the port is closed (connection refused).
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    ok = asyncio.run(
        server._send_webhook(
            f"http://127.0.0.1:{port}/hook", {"id": "ml-bad"}, job_id="ml-bad"
        )
    )
    out = capsys.readouterr().out
    assert ok is False
    assert "job=ml-bad" in out
    assert "attempt=2/2" in out
    assert "webhook failed" in out
    # Exception class must be logged; bare `str(TimeoutError())` used to be empty.
    assert "ClientConnectorError" in out or "Error" in out


# ── server: job lifecycle ────────────────────────────────────────────────────


def test_queue_status_is_single_flight_and_skips_terminal(server, monkeypatch):
    monkeypatch.setattr(server, "MAX_CONCURRENCY", 1)
    server.JOBS.clear()
    assert server._next_queue_status() == "IN_PROGRESS"
    server.JOBS["a"] = {"status": "IN_PROGRESS", "queued_at": time.time()}
    assert server._next_queue_status() == "IN_QUEUE"
    server.JOBS["a"]["status"] = "COMPLETED"
    assert server._next_queue_status() == "IN_PROGRESS"
    server.JOBS.clear()


def test_queued_job_cancelled_before_start_never_runs(server, monkeypatch):
    server.JOBS.clear()
    monkeypatch.setattr(server, "MAX_CONCURRENCY", 1)
    server.SEM = asyncio.Semaphore(1)
    calls = []

    def fake_infer(job_input):
        calls.append(job_input)
        return {
            "transcript": "should not run",
            "language": "it",
            "model": "multivsr",
            "segments": [],
            "error": None,
        }

    monkeypatch.setattr(server, "run_inference", fake_infer)
    server.JOBS["ml-q"] = {
        "status": "IN_QUEUE",
        "output": None,
        "error": None,
        "queued_at": time.time(),
        "meta": {},
        "language": "it",
    }

    async def scenario():
        await server.SEM.acquire()
        task = asyncio.create_task(server._run_job("ml-q", {"language": "it"}, None))
        await asyncio.sleep(0)
        # Simulate POST /cancel/{id} on the queued job.
        server.JOBS["ml-q"]["status"] = "CANCELLED"
        server.JOBS["ml-q"]["error"] = "cancelled (fallback path)"
        server.JOBS["ml-q"]["finished_at"] = time.time()
        server.SEM.release()
        await task

    asyncio.run(scenario())
    assert calls == []
    assert server.JOBS["ml-q"]["status"] == "CANCELLED"
    server.JOBS.clear()


def test_prune_jobs_removes_only_old_terminal_jobs(server, monkeypatch):
    monkeypatch.setattr(server, "JOB_RETENTION_S", 100.0)
    server.JOBS.clear()
    now = 10_000.0
    server.JOBS.update(
        {
            "old_ok": {"status": "COMPLETED", "finished_at": now - 200},
            "old_fail": {"status": "FAILED", "finished_at": now - 101},
            "new_ok": {"status": "COMPLETED", "finished_at": now - 50},
            "old_running": {"status": "IN_PROGRESS", "queued_at": now - 500},
            "queued": {"status": "IN_QUEUE", "queued_at": now - 500},
        }
    )
    removed = server._prune_jobs(now=now)
    assert removed == 2
    assert set(server.JOBS) == {"new_ok", "old_running", "queued"}
    server.JOBS.clear()


def test_health_exposes_gpu_queue_and_version(server, monkeypatch):
    server.JOBS.clear()
    server.JOBS["running"] = {"status": "IN_PROGRESS", "queued_at": time.time()}
    server.JOBS["waiting"] = {"status": "IN_QUEUE", "queued_at": time.time()}
    monkeypatch.setattr(server, "_gpu_free_mb", lambda: 12345)
    monkeypatch.setattr(server, "MAX_CONCURRENCY", 1)
    data = asyncio.run(server.health())
    assert data["status"] == "ok"
    assert data["service"] == server.SERVICE_NAME
    assert data["gpu_free_mb"] == 12345
    assert data["max_concurrency"] == 1
    assert data["in_progress"] == 1
    assert data["queued"] == 1
    assert data["version"]
    server.JOBS.clear()


# ── handler: download ────────────────────────────────────────────────────────


class _FakeResponse:
    def __init__(self, payload=b"ok"):
        self._buf = io.BytesIO(payload)

    def __enter__(self):
        return self._buf

    def __exit__(self, *exc):
        return False


def test_download_percent_encodes_non_ascii_url_and_sends_ua(handler, monkeypatch, tmp_path):
    seen = {}

    def fake_urlopen(req, timeout=0):
        seen["url"] = req.full_url
        seen["ua"] = req.get_header("User-agent")
        return _FakeResponse(b"video-bytes")

    monkeypatch.setattr(handler.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "input.mp4"
    handler._download("https://example.com/видео/测试 file.mp4?x=1&y=2", dest)
    assert dest.read_bytes() == b"video-bytes"
    assert seen["url"] == (
        "https://example.com/%D0%B2%D0%B8%D0%B4%D0%B5%D0%BE/"
        "%E6%B5%8B%E8%AF%95%20file.mp4?x=1&y=2"
    )
    assert seen["ua"] == "lipread-multilingual-worker/1.0"


def test_download_retries_transient_error_and_cleans_partial(handler, monkeypatch, tmp_path):
    monkeypatch.setattr(handler, "DOWNLOAD_ATTEMPTS", 3)
    monkeypatch.setattr(handler, "DOWNLOAD_BACKOFF_S", 0.01)
    sleeps = []
    monkeypatch.setattr(handler.time, "sleep", lambda s: sleeps.append(s))
    url = "https://example.com/v.mp4"
    calls = []

    def flaky_urlopen(req, timeout=0):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
        return _FakeResponse(b"final-bytes")

    monkeypatch.setattr(handler.urllib.request, "urlopen", flaky_urlopen)
    dest = tmp_path / "input.mp4"
    dest.write_bytes(b"stale-partial")
    handler._download(url, dest)
    assert dest.read_bytes() == b"final-bytes"
    assert len(calls) == 2
    assert sleeps == [0.01]


def test_download_does_not_retry_permanent_403(handler, monkeypatch, tmp_path):
    monkeypatch.setattr(handler, "DOWNLOAD_ATTEMPTS", 3)
    monkeypatch.setattr(handler, "DOWNLOAD_BACKOFF_S", 0.01)
    monkeypatch.setattr(handler.time, "sleep", lambda s: None)
    calls = []

    def forbidden(req, timeout=0):
        calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(handler.urllib.request, "urlopen", forbidden)
    dest = tmp_path / "input.mp4"
    with pytest.raises(urllib.error.HTTPError):
        handler._download("https://example.com/v.mp4", dest)
    assert len(calls) == 1
    assert not dest.exists()
