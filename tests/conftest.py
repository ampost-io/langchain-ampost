from __future__ import annotations

import json
from typing import Any

import httpx
from ampost import Ampost, AsyncAmpost

POST_ID = "4b8f6c1e-2d3a-4f5b-9c7d-1e2f3a4b5c6d"


class Recorder:
    """A mock Ampost API: answers each request with the next response and records the requests."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        if not self.responses:
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")
        return self.responses.pop(0)

    async def handle_async(self, request: httpx.Request) -> httpx.Response:
        return self(request)

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    def body(self, index: int = -1) -> Any:
        content = self.requests[index].content
        return json.loads(content) if content else None


def ok(body: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=body)


def page(items: list[Any], offset: int = 0, total: int | None = None) -> httpx.Response:
    total = len(items) if total is None else total
    return ok(
        {
            "data": items,
            "pagination": {"limit": 20, "offset": offset, "total": total, "hasMore": offset + len(items) < total},
        }
    )


def api_error(status: int, code: str, message: str, details: dict[str, Any] | None = None) -> httpx.Response:
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return httpx.Response(status, json={"error": error}, headers={"x-request-id": "req_123"})


def clients(recorder: Recorder) -> tuple[Ampost, AsyncAmpost]:
    return (
        Ampost(
            api_key="amp_test",
            base_url="https://api.test",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(recorder)),
        ),
        AsyncAmpost(
            api_key="amp_test",
            base_url="https://api.test",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder.handle_async)),
        ),
    )
