"""The guards in front of every endpoint: cross-site writes and oversized bodies."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import settings

from .conftest import FakeClient

LIMIT = settings.max_upload_bytes + settings.max_form_overhead_bytes


@pytest.mark.parametrize(
    "headers",
    [
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Origin": "https://elsewhere.example"},
        {"Origin": "http://testserver:8080"},
        {"Origin": "null"},
    ],
)
def test_cross_site_writes_are_refused(client: TestClient, drawing_model: FakeClient, headers: dict[str, str]) -> None:
    """Another site's page must not be able to start a billed drawing."""
    res = client.post("/api/generate", data={"prompt": "a fox"}, headers=headers)
    assert res.status_code == 403
    assert drawing_model.interactions.calls == []


@pytest.mark.parametrize(
    "headers",
    [
        {},  # curl and scripts
        {"Origin": "http://testserver"},  # our own page over plain HTTP
        {"Sec-Fetch-Site": "same-origin", "Origin": "https://public.example"},  # behind a proxy that rewrites Host
    ],
)
def test_own_page_and_scripts_are_served(
    client: TestClient, drawing_model: FakeClient, headers: dict[str, str]
) -> None:
    """The guard only concerns browsers acting for another site."""
    res = client.post("/api/generate", data={"prompt": "a fox"}, headers=headers)
    assert res.status_code == 200


def test_cross_site_reads_are_served(client: TestClient) -> None:
    """Following a link from another site is a cross-site GET."""
    assert client.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200


def test_oversized_body_is_cut_off_before_the_endpoint(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """The parser spools to disk, so the body must be stopped while it is still arriving."""
    monkeypatch.setattr(main, "_read_capped", lambda _: pytest.fail("the whole body was read"))
    res = client.post("/api/convert", files={"file": b"\0" * (LIMIT + 1)})
    assert res.status_code == 413
    assert res.json() == {"detail": "request body is too large"}
