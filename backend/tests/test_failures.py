"""Failure paths that need the potrace subprocess stubbed out (§4, §6)."""

import logging
import subprocess

import pytest
from fastapi.testclient import TestClient

from app import main, pipeline
from app.config import Settings

from .conftest import encode, two_block_image


def _upload() -> dict[str, tuple[str, bytes, str]]:
    return {"file": ("photo.png", encode(two_block_image(120, 120)), "image/png")}


def test_startup_fails_when_potrace_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse to boot rather than failing on the first user request."""

    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("potrace")

    monkeypatch.setattr(main.subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="not available"), TestClient(main.app):
        pass  # pragma: no cover - the context manager never opens


def test_startup_fails_when_potrace_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """A binary that is present but broken is just as fatal."""
    result = subprocess.CompletedProcess(args=[], returncode=1, stdout=b"", stderr=b"boom")
    monkeypatch.setattr(main.subprocess, "run", lambda *a, **k: result)
    with pytest.raises(RuntimeError, match="boom"), TestClient(main.app):
        pass  # pragma: no cover - the context manager never opens


def test_vectorize_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hung potrace must not pin the worker thread forever."""

    def hang(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="potrace", timeout=30)

    monkeypatch.setattr(pipeline.subprocess, "run", hang)
    with pytest.raises(pipeline.VectorizeError, match="timed out"):
        pipeline.vectorize(b"P4\n", fmt="svg", detail=5, size=(10, 10))


def test_vectorize_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the binary vanishes after startup, report it rather than raising OSError."""

    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("potrace")

    monkeypatch.setattr(pipeline.subprocess, "run", missing)
    with pytest.raises(pipeline.VectorizeError, match="not found"):
        pipeline.vectorize(b"P4\n", fmt="svg", detail=5, size=(10, 10))


def test_vectorize_failure_maps_to_500(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tracing failure is a server error, unlike bad input which is 400."""

    def boom(*args: object, **kwargs: object) -> None:
        raise pipeline.VectorizeError("potrace exploded")

    monkeypatch.setattr(main, "convert", boom)
    res = client.post("/api/convert", files=_upload(), data={"preview": "true"})
    assert res.status_code == 500
    assert res.json()["detail"] == "potrace exploded"


def test_startup_warns_when_the_image_model_is_unconfigured(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A service that cannot generate anything should say so at boot, not on the first request."""
    with caplog.at_level(logging.WARNING, logger="app.main"), TestClient(main.app):
        pass
    assert "Nothing can be generated" in caplog.text
    assert "GEMINI_API_KEY" in caplog.text


def test_startup_is_quiet_when_the_image_model_is_configured(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With credentials there is nothing to warn about."""
    monkeypatch.setattr(main, "settings", Settings(gemini_api_key="test-key"))
    with caplog.at_level(logging.WARNING, logger="app.main"), TestClient(main.app):
        pass
    assert "GEMINI_API_KEY" not in caplog.text


def test_vectorize_failure_on_generate_maps_to_500(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same tracing failure, reached from a description instead of a photo."""

    def boom(*args: object, **kwargs: object) -> None:
        raise pipeline.VectorizeError("potrace exploded")

    monkeypatch.setattr(main, "generate", boom)
    res = client.post("/api/generate", data={"prompt": "a cat"})
    assert res.status_code == 500
    assert res.json()["detail"] == "potrace exploded"
