"""
FindWay — Independent Equine HTTP admission tests.
"""

import pytest

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.items.middleware import VIRSBodyLimitMiddleware


EQUINE_PATH = "/api/v1/horse/retrieval/m01"
VIRS_PATH = "/api/v1/items/analyze"


# ============================================================
# TEST APPLICATION
# ============================================================

@pytest.fixture
def transport():

    app = FastAPI()

    @app.post(EQUINE_PATH)
    @app.post(VIRS_PATH)
    async def receive_body(request: Request):

        body = await request.body()

        return {"received": len(body)}

    virs = VIRSBodyLimitMiddleware(app)

    equine = VIRSBodyLimitMiddleware(
        virs,
        request_limits={
            EQUINE_PATH: 128,
        },
        capacity_detail="equine_capacity_exceeded",
    )

    with TestClient(equine) as client:
        yield client, virs, equine


# ============================================================
# CUSTOM REQUEST SIZE
# ============================================================

def test_equine_valid_request(transport):

    client, _, _ = transport

    response = client.post(
        EQUINE_PATH,
        content=b"a" * 64,
    )

    assert response.status_code == 200
    assert response.json()["received"] == 64


def test_equine_oversized_request(transport):

    client, _, _ = transport

    response = client.post(
        EQUINE_PATH,
        content=b"a" * 129,
    )

    assert response.status_code == 413


def test_equine_oversized_stream(transport):

    client, _, _ = transport

    response = client.post(
        EQUINE_PATH,
        content=iter([
            b"a" * 80,
            b"b" * 80,
        ]),
    )

    assert response.status_code == 413


# ============================================================
# INDEPENDENT ADMISSION CONTROL
# ============================================================

def test_equine_busy_does_not_block_virs(transport):

    client, _, equine = transport

    assert equine._admission_lock.acquire(
        blocking=False
    )

    try:

        response = client.post(
            EQUINE_PATH,
            content=b"a",
        )

        assert response.status_code == 503

        assert (
            response.json()["detail"]
            == "equine_capacity_exceeded"
        )

        virs_response = client.post(
            VIRS_PATH,
            content=b"a",
        )

        assert virs_response.status_code == 200

    finally:
        equine._admission_lock.release()


def test_virs_busy_does_not_block_equine(transport):

    client, virs, _ = transport

    assert virs._admission_lock.acquire(
        blocking=False
    )

    try:

        response = client.post(
            EQUINE_PATH,
            content=b"a",
        )

        assert response.status_code == 200

    finally:
        virs._admission_lock.release()
