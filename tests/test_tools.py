from __future__ import annotations

import json
from typing import Any

import pytest
from ampost import Ampost, AsyncAmpost
from langchain_core.tools import ToolException

from langchain_ampost import (
    AmpostCreatePost,
    AmpostGetPost,
    AmpostListAccounts,
    AmpostListPlatforms,
    AmpostListPosts,
    AmpostPostAnalytics,
    AmpostPublishPost,
    AmpostRetryPost,
    AmpostToolkit,
    AmpostValidatePost,
)

from .conftest import POST_ID, Recorder, api_error, clients, ok, page

POST = {"id": POST_ID, "status": "draft", "platformPosts": []}


def toolkit(recorder: Recorder, **kwargs: Any) -> AmpostToolkit:
    sync_client, async_client = clients(recorder)
    return AmpostToolkit(client=sync_client, async_client=async_client, **kwargs)


def tool(recorder: Recorder, name: str) -> Any:
    return next(t for t in toolkit(recorder).get_tools() if t.name == name)


# Toolkit ------------------------------------------------------------------------------------------------------


def test_toolkit_lists_every_tool() -> None:
    names = [t.name for t in toolkit(Recorder()).get_tools()]
    assert names == [
        "ampost_list_accounts",
        "ampost_list_platforms",
        "ampost_validate_post",
        "ampost_get_post",
        "ampost_list_posts",
        "ampost_post_analytics",
        "ampost_create_post",
        "ampost_publish_post",
        "ampost_retry_post",
    ]


def test_read_only_toolkit_has_no_writing_tools() -> None:
    names = {t.name for t in toolkit(Recorder(), read_only=True).get_tools()}
    assert names.isdisjoint({"ampost_create_post", "ampost_publish_post", "ampost_retry_post"})
    assert len(names) == 6


def test_tools_share_the_toolkit_clients() -> None:
    kit = toolkit(Recorder())
    for t in kit.get_tools():
        assert t.client is kit.client  # type: ignore[attr-defined]
        assert t.async_client is kit.async_client  # type: ignore[attr-defined]


def test_toolkit_builds_clients_from_an_api_key() -> None:
    kit = AmpostToolkit(api_key="amp_direct", base_url="https://api.test")
    assert isinstance(kit.client, Ampost)
    assert isinstance(kit.async_client, AsyncAmpost)
    assert kit.client.base_url == "https://api.test"
    assert kit.client._default_headers["User-Agent"].startswith("langchain-ampost/")


def test_toolkit_reads_the_key_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPOST_API_KEY", "amp_env")
    monkeypatch.setenv("AMPOST_BASE_URL", "https://env.test")
    assert AmpostToolkit().client.base_url == "https://env.test"


def test_toolkit_without_a_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AMPOST_API_KEY", raising=False)
    with pytest.raises(Exception, match="AMPOST_API_KEY"):
        AmpostToolkit()


def test_a_tool_builds_its_own_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPOST_API_KEY", "amp_env")
    t = AmpostGetPost()
    assert isinstance(t.client, Ampost)
    assert isinstance(t.async_client, AsyncAmpost)


def test_the_clients_are_not_serialized() -> None:
    t = tool(Recorder(), "ampost_get_post")
    assert "client" not in t.model_dump()
    assert "async_client" not in t.model_dump()


# Each tool's SDK call ----------------------------------------------------------------------------------------


def test_list_accounts() -> None:
    recorder = Recorder(page([{"id": "acc_1", "platform": "bluesky"}]))
    out = json.loads(tool(recorder, "ampost_list_accounts").invoke({"platform": "bluesky", "limit": 5}))
    assert recorder.last.method == "GET"
    assert recorder.last.url.path == "/api/accounts"
    assert dict(recorder.last.url.params) == {"platform": "bluesky", "limit": "5"}
    assert out["data"] == [{"id": "acc_1", "platform": "bluesky"}]
    assert out["pagination"]["total"] == 1


def test_list_platforms_walks_every_page_and_filters() -> None:
    recorder = Recorder(
        page([{"platform": "bluesky"}, {"platform": "threads"}], total=3),
        page([{"platform": "twitter"}], offset=2, total=3),
    )
    out = json.loads(tool(recorder, "ampost_list_platforms").invoke({"platforms": ["bluesky", "twitter"]}))
    assert [r.url.path for r in recorder.requests] == ["/api/platforms", "/api/platforms"]
    assert recorder.requests[0].url.params["limit"] == "100"
    assert recorder.requests[1].url.params["offset"] == "2"
    assert out == {"data": [{"platform": "bluesky"}, {"platform": "twitter"}]}


def test_list_platforms_without_a_filter_returns_all() -> None:
    recorder = Recorder(page([{"platform": "bluesky"}, {"platform": "threads"}]))
    out = json.loads(tool(recorder, "ampost_list_platforms").invoke({}))
    assert len(out["data"]) == 2


def test_validate_post_maps_every_field() -> None:
    recorder = Recorder(ok({"valid": True, "errors": [], "targets": []}))
    out = json.loads(
        tool(recorder, "ampost_validate_post").invoke(
            {
                "targets": [
                    {"platforms": ["bluesky", "twitter"]},
                    {"platforms": ["instagram"], "platform_set_id": "set_2"},
                ],
                "text": "Hello",
                "media": [{"url": "https://cdn.test/a.jpg", "type": "image", "alt_text": "A cat"}],
                "link_url": "https://ampost.io",
                "first_comment": "More soon",
                "media_fit": "crop",
                "options": {"bluesky": {"text": "Hi"}},
                "mode": "publish_now",
            }
        )
    )
    assert recorder.last.method == "POST"
    assert recorder.last.url.path == "/api/posts/validate"
    assert recorder.body() == {
        "targets": [{"platforms": ["bluesky", "twitter"]}, {"platforms": ["instagram"], "platformSetId": "set_2"}],
        "text": "Hello",
        "media": [{"url": "https://cdn.test/a.jpg", "type": "image", "altText": "A cat"}],
        "linkUrl": "https://ampost.io",
        "firstComment": "More soon",
        "mediaFit": "crop",
        "options": {"bluesky": {"text": "Hi"}},
        "publishNow": True,
    }
    assert out["valid"] is True


def test_create_post_as_a_draft_by_default() -> None:
    recorder = Recorder(ok(POST, 201))
    out = json.loads(
        tool(recorder, "ampost_create_post").invoke({"text": "Hi", "targets": [{"platforms": ["bluesky"]}]})
    )
    assert recorder.last.url.path == "/api/posts"
    assert recorder.body() == {"targets": [{"platforms": ["bluesky"]}], "text": "Hi"}
    assert recorder.last.headers["Idempotency-Key"]  # the SDK's own key
    assert out["id"] == POST_ID


def test_create_post_scheduled_with_a_thread_and_an_idempotency_key() -> None:
    recorder = Recorder(ok(POST, 201))
    tool(recorder, "ampost_create_post").invoke(
        {
            "text": "1/2",
            "targets": [{"platforms": ["twitter"]}],
            "thread": [{"text": "2/2", "media": [{"url": "https://cdn.test/v.mp4", "type": "video"}]}],
            "mode": "schedule",
            "scheduled_for": "2026-12-31T09:00:00Z",
            "idempotency_key": "launch-1",
        }
    )
    assert recorder.body() == {
        "targets": [{"platforms": ["twitter"]}],
        "text": "1/2",
        "thread": [{"text": "2/2", "media": [{"url": "https://cdn.test/v.mp4", "type": "video"}]}],
        "scheduledFor": "2026-12-31T09:00:00Z",
    }
    assert recorder.last.headers["Idempotency-Key"] == "launch-1"


def test_create_post_in_the_queue() -> None:
    recorder = Recorder(ok(POST, 201))
    tool(recorder, "ampost_create_post").invoke(
        {"text": "Hi", "targets": [{"platforms": ["threads"]}], "mode": "queue"}
    )
    assert recorder.body()["useQueue"] is True


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"mode": "schedule"}, "needs scheduled_for"),
        ({"mode": "publish_now", "scheduled_for": "2026-12-31T09:00:00Z"}, "only allowed with mode 'schedule'"),
    ],
)
def test_create_post_rejects_a_bad_schedule_without_calling_the_api(args: dict[str, Any], message: str) -> None:
    recorder = Recorder()
    out = tool(recorder, "ampost_create_post").invoke({"text": "Hi", "targets": [{"platforms": ["bluesky"]}], **args})
    assert message in out
    assert recorder.requests == []


def test_publish_post() -> None:
    recorder = Recorder(ok({**POST, "status": "posting"}))
    out = json.loads(tool(recorder, "ampost_publish_post").invoke({"post_id": POST_ID, "idempotency_key": "k1"}))
    assert recorder.last.method == "POST"
    assert recorder.last.url.path == f"/api/posts/{POST_ID}/publish"
    assert recorder.last.headers["Idempotency-Key"] == "k1"
    assert out["status"] == "posting"


def test_get_post() -> None:
    recorder = Recorder(ok(POST))
    out = json.loads(tool(recorder, "ampost_get_post").invoke({"post_id": POST_ID}))
    assert recorder.last.method == "GET"
    assert recorder.last.url.path == f"/api/posts/{POST_ID}"
    assert out == POST


def test_list_posts() -> None:
    recorder = Recorder(page([POST], total=40))
    out = json.loads(
        tool(recorder, "ampost_list_posts").invoke({"status": "failed", "search": "launch", "offset": 20, "limit": 20})
    )
    assert recorder.last.url.path == "/api/posts"
    assert dict(recorder.last.url.params) == {"status": "failed", "search": "launch", "limit": "20", "offset": "20"}
    assert out["pagination"]["hasMore"] is True


def test_retry_post_for_some_accounts() -> None:
    recorder = Recorder(ok({**POST, "status": "posting"}))
    tool(recorder, "ampost_retry_post").invoke({"post_id": POST_ID, "account_ids": ["acc_1"]})
    assert recorder.last.url.path == f"/api/posts/{POST_ID}/retry"
    assert recorder.body() == {"accountIds": ["acc_1"]}


def test_retry_post_for_every_failed_account() -> None:
    recorder = Recorder(ok({**POST, "status": "posting"}))
    tool(recorder, "ampost_retry_post").invoke({"post_id": POST_ID})
    assert recorder.body() is None


def test_post_analytics() -> None:
    recorder = Recorder(page([{"postId": POST_ID, "platformPosts": []}]))
    out = json.loads(tool(recorder, "ampost_post_analytics").invoke({"post_id": POST_ID, "account_id": "acc_1"}))
    assert recorder.last.url.path == "/api/analytics/posts"
    assert dict(recorder.last.url.params) == {"postId": POST_ID, "accountId": "acc_1"}
    assert out["data"][0]["postId"] == POST_ID


# Errors -------------------------------------------------------------------------------------------------------


def test_an_api_error_goes_back_to_the_model() -> None:
    recorder = Recorder(api_error(400, "CONTENT_TOO_LONG", "Text is too long for bluesky", {"maxLength": 300}))
    out = tool(recorder, "ampost_create_post").invoke({"text": "x" * 400, "targets": [{"platforms": ["bluesky"]}]})
    assert out == (
        "Ampost API error 400 CONTENT_TOO_LONG: Text is too long for bluesky\n"
        'Details: {"maxLength": 300}\n'
        "Request id: req_123"
    )


def test_an_api_error_raises_when_errors_are_not_handled() -> None:
    recorder = Recorder(api_error(404, "POST_NOT_FOUND", "No such post"))
    t = tool(recorder, "ampost_get_post")
    t.handle_tool_error = False
    with pytest.raises(ToolException, match="404 POST_NOT_FOUND: No such post"):
        t.invoke({"post_id": POST_ID})


def test_a_tool_call_returns_a_tool_message() -> None:
    recorder = Recorder(api_error(403, "INSUFFICIENT_SCOPE", "The key lacks posts:write"))
    message = tool(recorder, "ampost_publish_post").invoke(
        {"type": "tool_call", "id": "call_1", "name": "ampost_publish_post", "args": {"post_id": POST_ID}}
    )
    assert message.tool_call_id == "call_1"
    assert message.status == "error"
    assert "INSUFFICIENT_SCOPE" in message.content


# Async --------------------------------------------------------------------------------------------------------


async def test_ainvoke_uses_the_async_client() -> None:
    recorder = Recorder(ok(POST, 201), page([POST]), page([{"platform": "bluesky"}]))
    kit = toolkit(recorder)
    tools = {t.name: t for t in kit.get_tools()}
    created = json.loads(
        await tools["ampost_create_post"].ainvoke({"text": "Hi", "targets": [{"platforms": ["bluesky"]}]})
    )
    listed = json.loads(await tools["ampost_list_posts"].ainvoke({"status": "draft"}))
    platforms = json.loads(await tools["ampost_list_platforms"].ainvoke({}))
    assert created["id"] == POST_ID
    assert listed["data"] == [POST]
    assert platforms == {"data": [{"platform": "bluesky"}]}
    assert [r.url.path for r in recorder.requests] == ["/api/posts", "/api/posts", "/api/platforms"]


async def test_ainvoke_returns_api_errors() -> None:
    recorder = Recorder(api_error(409, "INVALID_STATUS_TRANSITION", "Only failed posts can be retried"))
    out = await tool(recorder, "ampost_retry_post").ainvoke({"post_id": POST_ID})
    assert out.startswith("Ampost API error 409 INVALID_STATUS_TRANSITION")


async def test_ainvoke_without_an_async_client_runs_the_sync_one() -> None:
    recorder = Recorder(ok(POST))
    sync_client, _ = clients(recorder)
    t = AmpostGetPost(client=sync_client)
    assert t.async_client is None
    assert json.loads(await t.ainvoke({"post_id": POST_ID})) == POST


@pytest.mark.parametrize(
    "cls",
    [
        AmpostListAccounts,
        AmpostListPlatforms,
        AmpostValidatePost,
        AmpostCreatePost,
        AmpostPublishPost,
        AmpostGetPost,
        AmpostListPosts,
        AmpostRetryPost,
        AmpostPostAnalytics,
    ],
)
def test_every_tool_has_a_schema_and_a_description(cls: type[Any]) -> None:
    sync_client, async_client = clients(Recorder())
    t = cls(client=sync_client, async_client=async_client)
    assert t.name.startswith("ampost_")
    assert len(t.description) > 80
    schema = t.tool_call_schema.model_json_schema()
    assert "client" not in schema.get("properties", {})
