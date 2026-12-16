"""LangChain tools for the Ampost API (https://ampost.io/docs?ref=github).

Each tool wraps one method of the official ``ampost`` SDK and returns the API's JSON response as a string.
"""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal, cast

from ampost import Ampost, AmpostError, APIError, AsyncAmpost, models
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

__all__ = [
    "AmpostBaseTool",
    "AmpostListAccounts",
    "AmpostListPlatforms",
    "AmpostValidatePost",
    "AmpostCreatePost",
    "AmpostPublishPost",
    "AmpostGetPost",
    "AmpostListPosts",
    "AmpostRetryPost",
    "AmpostPostAnalytics",
    "build_clients",
    "post_body",
]

Platform = Literal[
    "instagram",
    "facebook",
    "linkedin",
    "tiktok",
    "threads",
    "twitter",
    "discord",
    "telegram",
    "bluesky",
    "youtube",
    "pinterest",
]
PostStatus = Literal[
    "draft", "scheduled", "queued", "posting", "published", "partial", "failed", "discarded", "deleted"
]


def _user_agent() -> str:
    try:
        own = version("langchain-ampost")
    except PackageNotFoundError:  # pragma: no cover - only when run from a source tree
        own = "0"
    try:
        sdk = version("ampost")
    except PackageNotFoundError:  # pragma: no cover
        sdk = "0"
    return f"langchain-ampost/{own} ampost-python/{sdk}"


def build_clients(api_key: str | None = None, base_url: str | None = None) -> tuple[Ampost, AsyncAmpost]:
    """A sync and an async Ampost client for one key (default: ``AMPOST_API_KEY``)."""
    headers = {"User-Agent": _user_agent()}
    return (
        Ampost(api_key, base_url=base_url, default_headers=headers),
        AsyncAmpost(api_key, base_url=base_url, default_headers=headers),
    )


def _secret(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    return cast("str | None", value)


def _with_secret_key(values: dict[str, Any]) -> dict[str, Any]:
    """A copy of the init values with a plain-string ``api_key`` wrapped in ``SecretStr``."""
    values = dict(values)
    if isinstance(values.get("api_key"), str):
        values["api_key"] = SecretStr(values["api_key"])
    return values


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _tool_error(exc: AmpostError) -> ToolException:
    """An SDK error as a message the model can act on."""
    if isinstance(exc, APIError):
        lines = [f"Ampost API error {exc.status} {exc.code}: {exc.message}"]
        if exc.details:
            lines.append(f"Details: {_dump(exc.details)}")
        if exc.request_id:
            lines.append(f"Request id: {exc.request_id}")
        return ToolException("\n".join(lines))
    return ToolException(f"Ampost error: {exc}")


def _page(page: Any) -> dict[str, Any]:
    return {"data": page.data, "pagination": page.pagination}


# Input schemas ------------------------------------------------------------------------------------------------


class TargetInput(BaseModel):
    """Platforms of one platform set."""

    platforms: list[Platform] = Field(
        min_length=1,
        description="Platforms to post to. X is 'twitter'. Each needs a connected account in the platform set "
        "(see ampost_list_accounts).",
    )
    platform_set_id: str | None = Field(
        default=None,
        description="Platform set id (an account's platformSetId). Omit for the default set. List several targets "
        "with different sets to reach several accounts of one platform.",
    )


class MediaItemInput(BaseModel):
    url: str = Field(
        description="Public https URL of the image or video. Ampost converts it to each platform's limits."
    )
    type: Literal["image", "video"] = Field(description="Media kind.")
    alt_text: str | None = Field(default=None, description="Image description, sent where the platform takes it.")


class ThreadItemInput(BaseModel):
    text: str | None = Field(default=None, description="Text of this follow-up post.")
    media: list[MediaItemInput] | None = Field(default=None, description="Media of this follow-up post.")


class PostInput(BaseModel):
    """A post, as ampost_validate_post and ampost_create_post take it."""

    targets: list[TargetInput] = Field(
        min_length=1,
        description='Where the post goes: usually one entry, e.g. [{"platforms": ["bluesky", "threads"]}].',
    )
    text: str | None = Field(default=None, description="Post text.")
    media: list[MediaItemInput] | None = Field(default=None, description="Images and videos, in order.")
    link_url: str | None = Field(default=None, description="Link to attach, where the platform supports links.")
    first_comment: str | None = Field(
        default=None,
        description="Comment posted right after the post publishes (a reply on X, Threads and Bluesky). Every target "
        "platform must support it (ampost_list_platforms: firstComment.supported).",
    )
    thread: list[ThreadItemInput] | None = Field(
        default=None,
        description="Follow-up posts, each a reply to the one before (X, Bluesky, Threads). Not together with "
        "first_comment.",
    )
    media_fit: Literal["pad", "crop", "none"] | None = Field(
        default=None, description="How media is fitted to each platform's aspect ratio. Default: pad."
    )
    options: dict[str, dict[str, Any]] | None = Field(
        default=None,
        description='Per-platform settings keyed by platform, e.g. {"youtube": {"title": "..."}} or '
        '{"bluesky": {"text": "shorter text"}}. The JSON Schema of each platform\'s options is in '
        "ampost_list_platforms (options). Only use fields listed there.",
    )
    mode: Literal["draft", "publish_now", "schedule", "queue"] = Field(
        default="draft",
        description="draft: save without publishing. publish_now: publish right away. schedule: publish at "
        "scheduled_for. queue: the next free slot of the platform set's queue (one target only).",
    )
    scheduled_for: str | None = Field(
        default=None,
        description="ISO 8601 time in the future, e.g. 2026-12-31T09:00:00Z. Required with mode 'schedule', "
        "not allowed otherwise.",
    )


class CreatePostInput(PostInput):
    idempotency_key: str | None = Field(
        default=None,
        description="Optional key (max 24 hours): the same key with the same post returns the first result instead "
        "of posting twice. Reuse it when you retry a create that failed with a network error or timeout.",
    )


class PostIdInput(BaseModel):
    post_id: str = Field(description="The post's id (from ampost_create_post or ampost_list_posts).")


class PublishPostInput(PostIdInput):
    idempotency_key: str | None = Field(
        default=None, description="Optional key that keeps a retried call from acting twice."
    )


class RetryPostInput(PostIdInput):
    account_ids: list[str] | None = Field(
        default=None,
        description="Accounts to retry (platformPosts[].accountId). Default: every failed account.",
    )
    idempotency_key: str | None = Field(
        default=None, description="Optional key that keeps a retried call from acting twice."
    )


class PageInput(BaseModel):
    limit: int | None = Field(default=None, ge=1, le=100, description="Page size, 1-100. Default 20.")
    offset: int | None = Field(default=None, ge=0, description="Items to skip. Default 0.")


class ListAccountsInput(PageInput):
    platform: Platform | None = Field(default=None, description="Only accounts on this platform.")
    platform_set_id: str | None = Field(default=None, description="Only accounts in this platform set.")
    status: Literal["active", "revoked", "all"] | None = Field(
        default=None, description="active (default): accounts that can publish; revoked; or all."
    )


class ListPlatformsInput(BaseModel):
    platforms: list[Platform] | None = Field(
        default=None, description="Only these platforms. Default: all of them (a long answer)."
    )


class ListPostsInput(PageInput):
    status: PostStatus | None = Field(default=None, description="Only posts with this status.")
    platform: Platform | None = Field(default=None, description="Only posts with an account on this platform.")
    platform_set_id: str | None = Field(default=None, description="Only posts with an account in this platform set.")
    search: str | None = Field(default=None, description="Only posts whose text contains this (case-insensitive).")


class PostAnalyticsInput(PageInput):
    post_id: str | None = Field(default=None, description="Only this post. Default: every published post.")
    platform: Platform | None = Field(default=None, description="Only accounts on this platform.")
    platform_set_id: str | None = Field(default=None, description="Only accounts in this platform set.")
    account_id: str | None = Field(default=None, description="Only this account.")


def post_body(args: PostInput) -> models.CreatePostRequest:
    """The API request body for a PostInput."""
    if args.mode == "schedule" and not args.scheduled_for:
        raise ToolException("mode 'schedule' needs scheduled_for (an ISO 8601 time in the future).")
    if args.mode != "schedule" and args.scheduled_for:
        raise ToolException("scheduled_for is only allowed with mode 'schedule'.")
    targets: list[dict[str, Any]] = []
    for target in args.targets:
        entry: dict[str, Any] = {"platforms": list(target.platforms)}
        if target.platform_set_id:
            entry["platformSetId"] = target.platform_set_id
        targets.append(entry)
    body: dict[str, Any] = {"targets": targets}
    if args.text is not None:
        body["text"] = args.text
    if args.media:
        body["media"] = [_media(item) for item in args.media]
    if args.link_url is not None:
        body["linkUrl"] = args.link_url
    if args.first_comment is not None:
        body["firstComment"] = args.first_comment
    if args.thread:
        body["thread"] = [
            {
                **({"text": item.text} if item.text is not None else {}),
                **({"media": [_media(m) for m in item.media]} if item.media else {}),
            }
            for item in args.thread
        ]
    if args.media_fit is not None:
        body["mediaFit"] = args.media_fit
    if args.options:
        body["options"] = args.options
    if args.mode == "publish_now":
        body["publishNow"] = True
    elif args.mode == "schedule":
        body["scheduledFor"] = args.scheduled_for
    elif args.mode == "queue":
        body["useQueue"] = True
    return cast(models.CreatePostRequest, body)


def _media(item: MediaItemInput) -> dict[str, Any]:
    out: dict[str, Any] = {"url": item.url, "type": item.type}
    if item.alt_text is not None:
        out["altText"] = item.alt_text
    return out


def _idempotency(key: str | None) -> dict[str, Any]:
    return {"idempotency_key": key} if key else {}


# Tools --------------------------------------------------------------------------------------------------------


class AmpostBaseTool(BaseTool):
    """Shared plumbing: the SDK clients, error handling and JSON output.

    Pass ``client`` (an ``ampost.Ampost``) and optionally ``async_client`` (an ``ampost.AsyncAmpost``), or
    ``api_key`` (default: the ``AMPOST_API_KEY`` environment variable) to build both. Without
    ``async_client``, ``ainvoke`` runs the sync call in a thread.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Ampost = Field(default=None, exclude=True)  # type: ignore[assignment]  # set by _build_clients
    """The sync SDK client. Built from ``api_key`` when not given."""

    async_client: AsyncAmpost | None = Field(default=None, exclude=True)
    """The async SDK client, used by ``ainvoke``."""

    api_key: str | SecretStr | None = Field(default=None, exclude=True, repr=False)
    """API key for the clients this tool builds. Default: ``AMPOST_API_KEY``."""

    base_url: str | None = Field(default=None, exclude=True)
    """API base URL for the clients this tool builds. Default: ``AMPOST_BASE_URL``, else the production API."""

    handle_tool_error: bool | str | Any = True
    """Ampost API errors go back to the model as the tool's answer, so it can fix the input."""

    @model_validator(mode="before")
    @classmethod
    def _build_clients(cls, values: Any) -> Any:
        if not isinstance(values, dict) or values.get("client") is not None:
            return values
        values = _with_secret_key(values)
        sync_client, async_client = build_clients(_secret(values.get("api_key")), values.get("base_url"))
        values["client"] = sync_client
        values.setdefault("async_client", async_client)
        return values

    def _call(self, client: Ampost, args: Any) -> Any:
        raise NotImplementedError

    async def _acall(self, client: AsyncAmpost, args: Any) -> Any:
        raise NotImplementedError

    def _args(self, kwargs: dict[str, Any]) -> Any:
        schema = cast(type[BaseModel], self.args_schema)
        return schema.model_validate(kwargs)

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        args = self._args(kwargs)
        try:
            return _dump(self._call(self.client, args))
        except AmpostError as exc:
            raise _tool_error(exc) from exc

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        if self.async_client is None:
            return cast(str, await super()._arun(**kwargs))
        args = self._args(kwargs)
        try:
            return _dump(await self._acall(self.async_client, args))
        except AmpostError as exc:
            raise _tool_error(exc) from exc


class AmpostListAccounts(AmpostBaseTool):
    """Lists the connected social media accounts (``client.accounts.list``)."""

    name: str = "ampost_list_accounts"
    description: str = (
        "List the social media accounts connected to Ampost: id, platform, platformSetId, username, status and "
        "health (canPost, needsReconnect, issues). Call it first to see where the user can post. An account whose "
        "health says it cannot post must be reconnected by the user in the Ampost dashboard."
    )
    args_schema: type[BaseModel] = ListAccountsInput

    def _call(self, client: Ampost, args: ListAccountsInput) -> Any:
        return _page(
            client.accounts.list(
                platform=args.platform,
                platform_set_id=args.platform_set_id,
                status=args.status,
                limit=args.limit,
                offset=args.offset,
            )
        )

    async def _acall(self, client: AsyncAmpost, args: ListAccountsInput) -> Any:
        return _page(
            await client.accounts.list(
                platform=args.platform,
                platform_set_id=args.platform_set_id,
                status=args.status,
                limit=args.limit,
                offset=args.offset,
            )
        )


class AmpostListPlatforms(AmpostBaseTool):
    """Lists each platform's rules (``client.platforms.list``, every page)."""

    name: str = "ampost_list_platforms"
    description: str = (
        "Read each platform's rules: text length, link support, scheduling, first comment, thread, media types, "
        "counts and sizes, placements, availability (coming_soon platforms cannot be posted to yet) and the JSON "
        "Schema of its options. Read it before building a post instead of guessing platform limits; pass "
        "platforms to get only the ones you need."
    )
    args_schema: type[BaseModel] = ListPlatformsInput

    @staticmethod
    def _filter(items: list[Any], args: ListPlatformsInput) -> dict[str, Any]:
        if args.platforms:
            wanted = set(args.platforms)
            items = [item for item in items if item.get("platform") in wanted]
        return {"data": items}

    def _call(self, client: Ampost, args: ListPlatformsInput) -> Any:
        return self._filter(list(client.platforms.list(limit=100)), args)

    async def _acall(self, client: AsyncAmpost, args: ListPlatformsInput) -> Any:
        return self._filter(await client.platforms.list(limit=100).to_list(), args)


class AmpostValidatePost(AmpostBaseTool):
    """Checks a post without creating it (``client.posts.validate``)."""

    name: str = "ampost_validate_post"
    description: str = (
        "Check a post without creating, counting or publishing anything. Takes the same input as "
        "ampost_create_post and returns valid, the post's errors and, per platform, errors, warnings and the "
        "media conversion Ampost would do. Always call it before ampost_create_post and fix every error first."
    )
    args_schema: type[BaseModel] = PostInput

    def _call(self, client: Ampost, args: PostInput) -> Any:
        return client.posts.validate(post_body(args))

    async def _acall(self, client: AsyncAmpost, args: PostInput) -> Any:
        return await client.posts.validate(post_body(args))


class AmpostCreatePost(AmpostBaseTool):
    """Creates, schedules or publishes a post (``client.posts.create``)."""

    name: str = "ampost_create_post"
    description: str = (
        "Create a post on one or more platforms: as a draft (mode draft, the default), published right away "
        "(publish_now), at a time (schedule with scheduled_for) or in the next queue slot (queue). Publishing is "
        "public and cannot be taken back on every platform: call ampost_validate_post first, show the user the "
        "final text, media, platforms and time, and create with publish_now, schedule or queue only after the "
        "user confirms. Returns the post with its id, status and platformPosts (one result per account); follow "
        "it with ampost_get_post."
    )
    args_schema: type[BaseModel] = CreatePostInput

    def _call(self, client: Ampost, args: CreatePostInput) -> Any:
        return client.posts.create(post_body(args), **_idempotency(args.idempotency_key))

    async def _acall(self, client: AsyncAmpost, args: CreatePostInput) -> Any:
        return await client.posts.create(post_body(args), **_idempotency(args.idempotency_key))


class AmpostPublishPost(AmpostBaseTool):
    """Publishes a draft or scheduled post now (``client.posts.publish``)."""

    name: str = "ampost_publish_post"
    description: str = (
        "Publish a draft or scheduled post right away. Publishing is public: get the user's confirmation first. "
        "To publish again to accounts that failed, use ampost_retry_post."
    )
    args_schema: type[BaseModel] = PublishPostInput

    def _call(self, client: Ampost, args: PublishPostInput) -> Any:
        return client.posts.publish(args.post_id, **_idempotency(args.idempotency_key))

    async def _acall(self, client: AsyncAmpost, args: PublishPostInput) -> Any:
        return await client.posts.publish(args.post_id, **_idempotency(args.idempotency_key))


class AmpostGetPost(AmpostBaseTool):
    """Gets one post (``client.posts.get``)."""

    name: str = "ampost_get_post"
    description: str = (
        "Get one post by id: status, text, media, schedule and platformPosts, one entry per account with its "
        "status, publishedUrl and error. Use it to follow a post after creating it or to see why an account failed."
    )
    args_schema: type[BaseModel] = PostIdInput

    def _call(self, client: Ampost, args: PostIdInput) -> Any:
        return client.posts.get(args.post_id)

    async def _acall(self, client: AsyncAmpost, args: PostIdInput) -> Any:
        return await client.posts.get(args.post_id)


class AmpostListPosts(AmpostBaseTool):
    """Lists posts, newest first (``client.posts.list``, one page)."""

    name: str = "ampost_list_posts"
    description: str = (
        "List posts, newest created first, filtered by status (e.g. failed, scheduled), platform, platform set or "
        "text. Returns one page; pagination.hasMore says whether to call again with a larger offset."
    )
    args_schema: type[BaseModel] = ListPostsInput

    def _call(self, client: Ampost, args: ListPostsInput) -> Any:
        return _page(
            client.posts.list(
                status=args.status,
                platform=args.platform,
                platform_set_id=args.platform_set_id,
                search=args.search,
                limit=args.limit,
                offset=args.offset,
            )
        )

    async def _acall(self, client: AsyncAmpost, args: ListPostsInput) -> Any:
        return _page(
            await client.posts.list(
                status=args.status,
                platform=args.platform,
                platform_set_id=args.platform_set_id,
                search=args.search,
                limit=args.limit,
                offset=args.offset,
            )
        )


class AmpostRetryPost(AmpostBaseTool):
    """Publishes again to the accounts that failed (``client.posts.retry``)."""

    name: str = "ampost_retry_post"
    description: str = (
        "Publish a partial or failed post again to the accounts that failed (or only account_ids). Ampost already "
        "retries temporary failures by itself; call this after the cause is fixed (read the error in "
        "ampost_get_post first), and tell the user it publishes again."
    )
    args_schema: type[BaseModel] = RetryPostInput

    def _call(self, client: Ampost, args: RetryPostInput) -> Any:
        body: models.RetryPostRequest | None = {"accountIds": args.account_ids} if args.account_ids else None
        return client.posts.retry(args.post_id, body, **_idempotency(args.idempotency_key))

    async def _acall(self, client: AsyncAmpost, args: RetryPostInput) -> Any:
        body: models.RetryPostRequest | None = {"accountIds": args.account_ids} if args.account_ids else None
        return await client.posts.retry(args.post_id, body, **_idempotency(args.idempotency_key))


class AmpostPostAnalytics(AmpostBaseTool):
    """Post metrics per account (``client.analytics.list_posts``, one page)."""

    name: str = "ampost_post_analytics"
    description: str = (
        "Get metrics (views, reach, likes, comments, shares and more, null where the platform does not report "
        "them) of published posts, one entry per post and account. Filter by post_id, platform, platform set or "
        "account. Returns one page."
    )
    args_schema: type[BaseModel] = PostAnalyticsInput

    def _call(self, client: Ampost, args: PostAnalyticsInput) -> Any:
        return _page(
            client.analytics.list_posts(
                post_id=args.post_id,
                platform=args.platform,
                platform_set_id=args.platform_set_id,
                account_id=args.account_id,
                limit=args.limit,
                offset=args.offset,
            )
        )

    async def _acall(self, client: AsyncAmpost, args: PostAnalyticsInput) -> Any:
        return _page(
            await client.analytics.list_posts(
                post_id=args.post_id,
                platform=args.platform,
                platform_set_id=args.platform_set_id,
                account_id=args.account_id,
                limit=args.limit,
                offset=args.offset,
            )
        )
