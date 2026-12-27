"""FindWay VIRS — ASGI request admission protection.

Responsibilities:
    - Reject oversized requests before multipart parsing
    - Validate declared and actual request body size
    - Bound concurrent VIRS request buffering
    - Preserve existing CNN endpoint behavior
    - Keep diagnostic endpoints independently accessible

This middleware applies only to VIRS inference endpoints.
"""

from __future__ import annotations

from threading import Lock

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.items.config import DEFAULT_CONFIG


# ============================================================
# REQUEST SIZE POLICY
# ============================================================

MAX_IMAGE_BYTES = DEFAULT_CONFIG.runtime.max_image_bytes

MULTIPART_OVERHEAD_BYTES = 64 * 1024

REQUEST_LIMITS = {
    "/api/v1/items/analyze": (
        MAX_IMAGE_BYTES + MULTIPART_OVERHEAD_BYTES
    ),
    "/api/v1/items/verify-pair": (
        2 * MAX_IMAGE_BYTES + MULTIPART_OVERHEAD_BYTES
    ),
}


# ============================================================
# ASGI REQUEST PROTECTION
# ============================================================

class VIRSBodyLimitMiddleware:
    """Bound configured request bodies before multipart parsing."""

    def __init__(
        self,
        app: ASGIApp,
        request_limits: dict[str, int] | None = None,
        capacity_detail: str = "virs_capacity_exceeded",
    ) -> None:

        self.app = app

        self._request_limits = dict(
            REQUEST_LIMITS
            if request_limits is None
            else request_limits
        )

        self._capacity_detail = capacity_detail

        # Independent HTTP admission control.
        # Protects request buffering and downstream processing.
        self._admission_lock = Lock()

    @staticmethod
    async def reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        detail: str,
        headers: dict[str, str] | None = None,
    ) -> None:

        response = JSONResponse(
            status_code=status_code,
            content={"detail": detail},
            headers=headers,
        )

        await response(scope, receive, send)

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:

        # Preserve non-HTTP traffic and existing CNN routes.
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
        ):
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "").rstrip("/")

        limit = self._request_limits.get(path)

        if limit is None:
            await self.app(scope, receive, send)
            return

        # ----------------------------------------------------
        # Validate declared Content-Length
        # ----------------------------------------------------

        content_lengths = [
            value
            for key, value in scope.get("headers", [])
            if key.lower() == b"content-length"
        ]

        declared_size = None

        if content_lengths:

            if (
                len(content_lengths) != 1
                or not content_lengths[0].isdigit()
            ):
                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "invalid_content_length",
                )
                return

            try:
                declared_size = int(content_lengths[0])

            except ValueError:
                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "invalid_content_length",
                )
                return

            if declared_size > limit:
                await self.reject(
                    scope,
                    receive,
                    send,
                    413,
                    "request_body_too_large",
                )
                return

        # ----------------------------------------------------
        # Bounded request admission
        # ----------------------------------------------------

        if not self._admission_lock.acquire(blocking=False):

            await self.reject(
                scope,
                receive,
                send,
                503,
                self._capacity_detail,
                headers={"Retry-After": "1"},
            )

            return

        try:

            # Validate actual body size independently of headers.
            # Buffer only accepted chunks.
            chunks: list[bytes] = []

            total_bytes = 0

            while True:

                message = await receive()

                if message["type"] == "http.disconnect":
                    return

                if message["type"] != "http.request":
                    continue

                chunk = message.get("body", b"")

                total_bytes += len(chunk)

                if total_bytes > limit:

                    await self.reject(
                        scope,
                        receive,
                        send,
                        413,
                        "request_body_too_large",
                    )

                    return

                if chunk:
                    chunks.append(chunk)

                if not message.get("more_body", False):
                    break

            # Reject inconsistent request framing.
            if (
                declared_size is not None
                and declared_size != total_bytes
            ):
                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "content_length_mismatch",
                )
                return

            # ------------------------------------------------
            # Replay validated body to FastAPI
            # ------------------------------------------------

            buffered_chunks = iter(chunks)

            remaining = len(chunks)

            body_completed = False

            async def replay_receive():

                nonlocal remaining, body_completed

                if body_completed:
                    return await receive()

                if remaining == 0:

                    body_completed = True

                    return {
                        "type": "http.request",
                        "body": b"",
                        "more_body": False,
                    }

                chunk = next(buffered_chunks)

                remaining -= 1

                if remaining == 0:
                    body_completed = True

                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": remaining > 0,
                }

            await self.app(
                scope,
                replay_receive,
                send,
            )

        finally:
            self._admission_lock.release()
