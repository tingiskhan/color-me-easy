"""FastAPI application. Stateless: nothing is written to disk, nothing persists between requests."""

import logging
import os
import subprocess
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.generative import FAILURE_MESSAGES, FailureReason, Options
from app.guards import BodyLimit, CrossSiteGuard
from app.pipeline import Conversion, GenerationUnavailableError, PipelineError, VectorizeError, convert, generate
from app.storage import page_content, persist, recent_pages, storage_status

# Repo layout: backend/app/main.py -> repo root -> frontend/. Overridable so the container can
# mount the frontend wherever it likes.
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", Path(__file__).resolve().parents[2] / "frontend"))
INDEX_HTML = FRONTEND_DIR / "index.html"

MEDIA_TYPES = {"svg": "image/svg+xml", "pdf": "application/pdf"}

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Verify potrace is present before accepting traffic."""
    # Fail loudly at deploy time, not on the first user request.
    try:
        # Blocking is fine here: nothing is served until startup finishes.
        proc = subprocess.run(  # noqa: ASYNC221
            ["potrace", "--version"],  # noqa: S607 - found on PATH, as on every supported platform
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("potrace is not available; install it before starting the service") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"potrace --version failed: {proc.stderr.decode(errors='replace')}")

    if not settings.gemini_enabled:
        logger.warning(
            "No Gemini API key configured. Nothing can be generated until GEMINI_API_KEY is set: "
            "every request for a colouring page will be refused."
        )
    yield


app = FastAPI(title="ColorMe Easy", lifespan=lifespan)
app.add_middleware(BodyLimit, max_bytes=settings.max_upload_bytes + settings.max_form_overhead_bytes)
app.add_middleware(CrossSiteGuard)  # added last, so it runs first
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


def _read_capped(upload: UploadFile) -> bytes:
    """Read the upload in chunks, aborting past the exact cap. BodyLimit has already bounded the body."""
    chunks: list[bytes] = []
    total = 0
    while chunk := upload.file.read(settings.upload_chunk_bytes):
        total += len(chunk)
        if total > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"upload exceeds {settings.max_upload_bytes} bytes")
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status_code=400, detail="empty upload")
    return b"".join(chunks)


def _respond(
    source: bytes | None,
    result: Conversion,
    options: Options,
    fmt: str,
    duration_ms: int,
) -> Response:
    """Keep the finished page, then serve it."""
    # Every generation is kept, preview or not: the model call has already been paid for, so
    # discarding the result wastes the spend and hides it from the gallery.
    persist(source, result, options, MEDIA_TYPES[fmt], duration_ms)

    headers = {}
    if not options.preview:
        headers["Content-Disposition"] = f'attachment; filename="coloring-page.{fmt}"'
    return Response(content=result.data, media_type=MEDIA_TYPES[fmt], headers=headers)


def _unavailable(exc: GenerationUnavailableError) -> HTTPException:
    """The image model did not draw the page, so the reason is the answer."""
    # A refusal is about this request; everything else is about the service.
    return HTTPException(
        status_code=422 if exc.reason is FailureReason.REFUSED else 503,
        detail=FAILURE_MESSAGES[exc.reason],
        headers={"X-Colorme-Failure-Reason": exc.reason.value},
    )


# Declared `def`, not `async def`: the pipeline blocks on a multi-second model call, so Starlette
# must run it in the threadpool. An async endpoint here would block the event loop throughout.
# The parameter list is the multipart contract; folding it into a model would hide the API
# surface from FastAPI's schema for no benefit.
@app.post("/api/convert")
def convert_endpoint(  # noqa: PLR0913
    *,
    file: Annotated[UploadFile, File()],
    format: Annotated[Literal["svg", "pdf"], Form()] = "svg",  # noqa: A002 - part of the API contract
    detail: Annotated[int, Form(ge=1, le=10)] = 5,
    thickness: Annotated[int, Form(ge=1, le=5)] = 3,
    preview: Annotated[bool, Form()] = False,
    instructions: Annotated[str, Form(max_length=500)] = "",
) -> Response:
    """Convert an uploaded photo into an SVG or print-ready PDF colouring page."""
    data = _read_capped(file)

    try:
        options = Options(
            detail=detail,
            thickness=thickness,
            preview=preview,
            instructions=instructions[: settings.max_instruction_chars],
        )
        started = time.monotonic()
        result = convert(data, fmt=format, options=options)
        duration_ms = round((time.monotonic() - started) * 1000)
    except PipelineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GenerationUnavailableError as exc:
        raise _unavailable(exc) from exc
    except VectorizeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _respond(data, result, options, format, duration_ms)


@app.post("/api/generate")
def generate_endpoint(  # noqa: PLR0913
    *,
    prompt: Annotated[str, Form(min_length=1, max_length=500)],
    orientation: Annotated[Literal["portrait", "landscape"], Form()] = "portrait",
    format: Annotated[Literal["svg", "pdf"], Form()] = "svg",  # noqa: A002 - part of the API contract
    detail: Annotated[int, Form(ge=1, le=10)] = 5,
    thickness: Annotated[int, Form(ge=1, le=5)] = 3,
    preview: Annotated[bool, Form()] = False,
) -> Response:
    """Draw an SVG or print-ready PDF colouring page from a description, with no photo."""
    subject = prompt.strip()[: settings.max_instruction_chars]
    if not subject:
        raise HTTPException(status_code=422, detail="prompt must not be blank")

    try:
        options = Options(detail=detail, thickness=thickness, preview=preview, instructions=subject)
        started = time.monotonic()
        result = generate(options, orientation, fmt=format)
        duration_ms = round((time.monotonic() - started) * 1000)
    except GenerationUnavailableError as exc:
        raise _unavailable(exc) from exc
    except VectorizeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _respond(None, result, options, format, duration_ms)


@app.get("/api/status")
def status() -> dict[str, object]:
    """Say up front whether pages can be generated, so nobody waits only to be told they cannot."""
    available = settings.gemini_enabled
    return {
        "available": available,
        "model": settings.gemini_model if available else None,
        "message": None if available else FAILURE_MESSAGES[FailureReason.NOT_CONFIGURED],
        "storage": storage_status(),
    }


@app.get("/api/pages")
def pages(limit: Annotated[int, Query(ge=1, le=100)] = 24) -> dict[str, object]:
    """Previously generated pages. Empty when storage is not configured."""
    return {"pages": recent_pages(limit)}


@app.get("/api/pages/{page_id}/content")
def page_bytes(page_id: uuid.UUID) -> Response:
    """Serve a stored page, so it can be viewed, printed and downloaded like a fresh one."""
    found = page_content(page_id)
    if found is None:
        raise HTTPException(status_code=404, detail="page not found")
    data, content_type = found
    return Response(content=data, media_type=content_type)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness/readiness probe."""
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    """Serve the single-file frontend."""
    # Revalidate on every load. With no directive a browser guesses a freshness lifetime from
    # Last-Modified and keeps showing the previous release's page after a deploy.
    return FileResponse(INDEX_HTML, media_type="text/html", headers={"Cache-Control": "no-cache"})
