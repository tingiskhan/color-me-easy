"""Request guards that run before any endpoint, and before the body is read."""

from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def is_cross_site(headers: Headers) -> bool:
    """Whether a browser sent this request on behalf of another site.

    Browsers send `Sec-Fetch-Site` only to HTTPS and localhost, so on plain HTTP the `Origin` is
    compared with the `Host` instead. Clients that send neither, such as curl, are not browsers
    acting for a page and are let through.

    Args:
        headers: The request headers.

    Returns:
        True if the request came from a page on another origin.
    """
    fetch_site = headers.get("sec-fetch-site")
    if fetch_site is not None:
        return fetch_site not in {"same-origin", "none"}
    origin = headers.get("origin")
    return origin is not None and urlsplit(origin).netloc.lower() != headers.get("host", "").lower()


class CrossSiteGuard:
    """Refuse state-changing requests made by other sites' pages.

    There is no sign-in and every page drawn is billed, so without this any website open in a
    browser that can reach the service could spend the operator's money.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap `app`."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Answer 403 to a cross-site write; pass everything else on."""
        if scope["type"] == "http" and scope["method"] not in SAFE_METHODS and is_cross_site(Headers(scope=scope)):
            response = JSONResponse({"detail": "cross-site requests are not allowed"}, status_code=403)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


class BodyLimit:
    """Stop reading a request body once it passes a limit.

    The multipart parser spools the whole body to a temporary file before an endpoint runs, so a
    cap inside the endpoint is too late to protect the disk.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        """Wrap `app`, allowing bodies of up to `max_bytes`."""
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Count body bytes as they arrive. Content-Length is not trusted."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        total = 0

        async def limited_receive() -> Message:
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > self.max_bytes:
                # FastAPI lets an HTTPException raised while it reads the body through as the response.
                raise HTTPException(status_code=413, detail="request body is too large")
            return message

        await self.app(scope, limited_receive, send)
