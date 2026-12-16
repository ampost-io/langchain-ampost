"""LangChain's standard unit tests (langchain-tests) for every Ampost tool. No network."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_ampost import (
    AmpostCreatePost,
    AmpostGetPost,
    AmpostListAccounts,
    AmpostListPlatforms,
    AmpostListPosts,
    AmpostPostAnalytics,
    AmpostPublishPost,
    AmpostRetryPost,
    AmpostValidatePost,
)

from .conftest import POST_ID

_POST = {"text": "Hello", "targets": [{"platforms": ["bluesky", "threads"]}]}


class _Base(ToolsUnitTests):
    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "amp_test"}

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return {"AMPOST_API_KEY": "amp_env"}, {}, {}


class TestListAccounts(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostListAccounts

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"platform": "instagram"}


class TestListPlatforms(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostListPlatforms

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"platforms": ["tiktok"]}


class TestValidatePost(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostValidatePost

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {**_POST, "mode": "publish_now"}


class TestCreatePost(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostCreatePost

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {**_POST, "mode": "schedule", "scheduled_for": "2026-12-31T09:00:00Z", "idempotency_key": "k1"}


class TestPublishPost(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostPublishPost

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"post_id": POST_ID}


class TestGetPost(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostGetPost

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"post_id": POST_ID}


class TestListPosts(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostListPosts

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"status": "scheduled", "limit": 10}


class TestRetryPost(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostRetryPost

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"post_id": POST_ID, "account_ids": ["acc_1"]}


class TestPostAnalytics(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AmpostPostAnalytics

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"post_id": POST_ID}
