"""FindWay VIRS — ASGI request protection tests.

No real model initialization is required.
"""

import asyncio
import json

from unittest.mock import AsyncMock

import pytest

import app.items.middleware as middleware_module

from app.items.middleware import VIRSBodyLimitMiddleware


ANALYZE = "/api/v1/items/analyze"
VERIFY = "/api/v1/items/verify-pair"


# ============================================================
# TEST ENVIRONMENT
# ============================================================

@pytest.fixture(autouse=True)
def small_request_limits(monkeypatch):

    monkeypatch.setattr(
        middleware_module,
        "REQUEST_LIMITS",
        {
            ANALYZE: 16,
            VERIFY: 32,
        },
    )


async def downstream(scope, receive, send):
    """Simulate an application consuming the complete body."""

    body = bytearray()

    while True:

        message = await receive()

        if message["type"] == "http.disconnect":
            return

        body.extend(message.get("body", b""))

        if not message.get("more_body", False):
            break

    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [],
    })

    await send({
        "type": "http.response.body",
        "body": bytes(body),
    })


async def invoke(
    middleware,
    *,
    path=ANALYZE,
    method="POST",
    headers=None,
    chunks=None,
    messages=None,
):

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": headers or [],
    }

    if messages is None:

        chunks = chunks if chunks is not None else [b""]

        messages = [
            {
                "type": "http.request",
                "body": chunk,
                "more_body": index < len(chunks) - 1,
            }
            for index, chunk in enumerate(chunks)
        ]

    queue = iter(messages)

    async def receive():

        return next(
            queue,
            {"type": "http.disconnect"},
        )

    output = []

    async def send(message):
        output.append(message)

    await middleware(scope, receive, send)

    return output


def response_status(output):

    return next(
        message["status"]
        for message in output
        if message["type"] == "http.response.start"
    )


def response_body(output):

    return b"".join(
        message.get("body", b"")
        for message in output
        if message["type"] == "http.response.body"
    )


def response_detail(output):

    return json.loads(
        response_body(output)
    )["detail"]


# ============================================================
# ACCEPTED REQUESTS
# ============================================================

def test_valid_declared_size():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        headers=[(b"content-length", b"4")],
        chunks=[b"test"],
    ))

    assert response_status(output) == 200
    assert response_body(output) == b"test"


def test_exact_limit_accepted():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        chunks=[b"x" * 16],
    ))

    assert response_status(output) == 200


def test_chunked_body_replayed_correctly():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        chunks=[b"abc", b"", b"def", b"ghi"],
    ))

    assert response_status(output) == 200
    assert response_body(output) == b"abcdefghi"


def test_empty_body_replayed():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        chunks=[b""],
    ))

    assert response_status(output) == 200
    assert response_body(output) == b""


def test_pair_has_independent_limit():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        path=VERIFY,
        chunks=[b"x" * 32],
    ))

    assert response_status(output) == 200


# ============================================================
# SIZE PROTECTION
# ============================================================

def test_declared_oversized_body_rejected():

    app = AsyncMock()

    middleware = VIRSBodyLimitMiddleware(app)

    output = asyncio.run(invoke(
        middleware,
        headers=[(b"content-length", b"17")],
    ))

    assert response_status(output) == 413

    assert (
        response_detail(output)
        == "request_body_too_large"
    )

    app.assert_not_called()


def test_actual_oversized_body_rejected():

    app = AsyncMock()

    middleware = VIRSBodyLimitMiddleware(app)

    output = asyncio.run(invoke(
        middleware,
        chunks=[b"x" * 17],
    ))

    assert response_status(output) == 413

    app.assert_not_called()


def test_chunked_oversized_body_rejected():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        chunks=[b"x" * 8, b"y" * 9],
    ))

    assert response_status(output) == 413


def test_underreported_size_cannot_bypass_limit():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        headers=[(b"content-length", b"4")],
        chunks=[b"x" * 17],
    ))

    assert response_status(output) == 413


def test_pair_oversized_body_rejected():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        path=VERIFY,
        chunks=[b"x" * 33],
    ))

    assert response_status(output) == 413


# ============================================================
# INVALID REQUEST FRAMING
# ============================================================

@pytest.mark.parametrize(
    "value",
    [b"-1", b"abc", b"", b"1.5"],
)
def test_invalid_content_length(value):

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        headers=[(b"content-length", value)],
    ))

    assert response_status(output) == 400

    assert (
        response_detail(output)
        == "invalid_content_length"
    )


def test_duplicate_content_length_rejected():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        headers=[
            (b"content-length", b"4"),
            (b"content-length", b"4"),
        ],
        chunks=[b"test"],
    ))

    assert response_status(output) == 400


def test_content_length_mismatch():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        headers=[(b"content-length", b"5")],
        chunks=[b"test"],
    ))

    assert response_status(output) == 400

    assert (
        response_detail(output)
        == "content_length_mismatch"
    )


# ============================================================
# ENDPOINT ISOLATION
# ============================================================

@pytest.mark.parametrize(
    "path",
    [
        "/moderate",
        "/recognize",
        "/api/v1/biometrics/example",
    ],
)
def test_existing_cnn_routes_unchanged(path):

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        path=path,
        chunks=[b"x" * 100],
    ))

    assert response_status(output) == 200


def test_diagnostics_bypass_admission_lock():

    middleware = VIRSBodyLimitMiddleware(downstream)

    assert middleware._admission_lock.acquire(
        blocking=False
    )

    try:

        output = asyncio.run(invoke(
            middleware,
            path="/api/v1/items/ready",
            method="GET",
        ))

        assert response_status(output) == 200

    finally:
        middleware._admission_lock.release()


# ============================================================
# CAPACITY AND FAILURE CONTAINMENT
# ============================================================

def test_concurrent_request_rejected():

    middleware = VIRSBodyLimitMiddleware(downstream)

    assert middleware._admission_lock.acquire(
        blocking=False
    )

    try:

        output = asyncio.run(invoke(middleware))

        assert response_status(output) == 503

        assert (
            response_detail(output)
            == "virs_capacity_exceeded"
        )

    finally:
        middleware._admission_lock.release()


def test_lock_released_after_oversized_body():

    middleware = VIRSBodyLimitMiddleware(downstream)

    failed = asyncio.run(invoke(
        middleware,
        chunks=[b"x" * 17],
    ))

    assert response_status(failed) == 413

    recovered = asyncio.run(invoke(
        middleware,
        chunks=[b"test"],
    ))

    assert response_status(recovered) == 200


def test_lock_released_after_disconnect():

    middleware = VIRSBodyLimitMiddleware(downstream)

    output = asyncio.run(invoke(
        middleware,
        messages=[
            {
                "type": "http.request",
                "body": b"partial",
                "more_body": True,
            },
            {"type": "http.disconnect"},
        ],
    ))

    assert output == []

    assert middleware._admission_lock.acquire(
        blocking=False
    )

    middleware._admission_lock.release()


def test_lock_released_after_downstream_failure():

    async def failing_app(scope, receive, send):
        raise RuntimeError("Synthetic failure")

    middleware = VIRSBodyLimitMiddleware(failing_app)

    with pytest.raises(RuntimeError):

        asyncio.run(invoke(
            middleware,
            chunks=[b"test"],
        ))

    assert middleware._admission_lock.acquire(
        blocking=False
    )

    middleware._admission_lock.release()
