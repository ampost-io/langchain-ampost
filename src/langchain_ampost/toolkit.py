"""The Ampost toolkit: every tool, sharing one pair of SDK clients."""

from __future__ import annotations

from typing import Any, cast

from ampost import Ampost, AsyncAmpost
from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import ConfigDict, Field, SecretStr, model_validator

from .tools import (
    AmpostBaseTool,
    AmpostCreatePost,
    AmpostGetPost,
    AmpostListAccounts,
    AmpostListPlatforms,
    AmpostListPosts,
    AmpostPostAnalytics,
    AmpostPublishPost,
    AmpostRetryPost,
    AmpostValidatePost,
    _secret,
    _with_secret_key,
    build_clients,
)

#: Tools that only read: they never create, publish or change anything.
READ_ONLY_TOOLS: tuple[type[AmpostBaseTool], ...] = (
    AmpostListAccounts,
    AmpostListPlatforms,
    AmpostValidatePost,
    AmpostGetPost,
    AmpostListPosts,
    AmpostPostAnalytics,
)
#: Tools that create or publish posts.
WRITE_TOOLS: tuple[type[AmpostBaseTool], ...] = (AmpostCreatePost, AmpostPublishPost, AmpostRetryPost)


class AmpostToolkit(BaseToolkit):
    """Tools to post to social media through Ampost (https://ampost.io/docs?ref=github).

    Setup:
        .. code-block:: bash

            pip install -U langchain-ampost
            export AMPOST_API_KEY="amp_..."

    Instantiate:
        .. code-block:: python

            from langchain_ampost import AmpostToolkit

            toolkit = AmpostToolkit()  # reads AMPOST_API_KEY
            # or AmpostToolkit(api_key="amp_..."), AmpostToolkit(client=Ampost(...)),
            # or AmpostToolkit(read_only=True) for an agent that must not post

    Tools:
        .. code-block:: python

            tools = toolkit.get_tools()
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Ampost = Field(default=None, exclude=True)  # type: ignore[assignment]  # set by _build_clients
    """The sync SDK client every tool shares."""

    async_client: AsyncAmpost | None = Field(default=None, exclude=True)
    """The async SDK client for ``ainvoke``. Without it, async calls run the sync client in a thread."""

    api_key: str | SecretStr | None = Field(default=None, exclude=True, repr=False)
    """API key for the clients the toolkit builds when ``client`` is not given. Default: ``AMPOST_API_KEY``."""

    base_url: str | None = Field(default=None, exclude=True)
    """API base URL for the clients the toolkit builds. Default: ``AMPOST_BASE_URL``, else the production API."""

    read_only: bool = False
    """Only the tools that read: no creating, publishing or retrying posts."""

    @model_validator(mode="before")
    @classmethod
    def _build_clients(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        values = _with_secret_key(values)
        if values.get("client") is None:
            sync_client, async_client = build_clients(_secret(values.get("api_key")), values.get("base_url"))
            values["client"] = sync_client
            values.setdefault("async_client", async_client)
        return values

    def get_tools(self) -> list[BaseTool]:
        classes = READ_ONLY_TOOLS if self.read_only else READ_ONLY_TOOLS + WRITE_TOOLS
        return [cast(Any, cls)(client=self.client, async_client=self.async_client) for cls in classes]
