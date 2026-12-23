# langchain-ampost

[![PyPI](https://img.shields.io/pypi/v/langchain-ampost)](https://pypi.org/project/langchain-ampost/)

LangChain tools for [Ampost](https://ampost.io?ref=github), the social media publishing API: give an
agent tools to check, publish, schedule and track posts on Instagram, Facebook, LinkedIn, Threads, TikTok, X,
YouTube, Pinterest, Bluesky, Telegram and Discord.

- `AmpostToolkit` with nine tools, built on the official [`ampost`](https://pypi.org/project/ampost/) Python SDK
- A `read_only` mode for agents that must not post
- Sync and async (`invoke` and `ainvoke`)
- Ampost API errors come back to the model as readable tool output, so it can fix its input

## Install

```sh
pip install langchain-ampost
```

Python 3.10+, `langchain-core` 0.3 or 1.x.

## Authentication

Create an API key in [Setup → API keys](https://ampost.io/app/settings/api-keys?ref=github) and connect
your accounts in the [dashboard](https://ampost.io/app?ref=github). The toolkit reads `AMPOST_API_KEY`:

```sh
export AMPOST_API_KEY="amp_..."
```

or takes the key or a ready SDK client:

```python
from ampost import Ampost, AsyncAmpost
from langchain_ampost import AmpostToolkit

toolkit = AmpostToolkit()  # AMPOST_API_KEY
toolkit = AmpostToolkit(api_key="amp_...")
toolkit = AmpostToolkit(client=Ampost(), async_client=AsyncAmpost())
toolkit = AmpostToolkit(read_only=True)  # no create, publish or retry
```

A key has scopes and can be limited to some platform sets. In approval mode, a drafts-only key
(`posts:propose`) never publishes: the agent's posts become drafts that wait for an approver. See
[scopes](https://ampost.io/docs/authentication?ref=github#scopes) and [approval mode](https://ampost.io/docs/approval-mode?ref=github).

## Quick start

With a LangChain agent (`pip install langchain langchain-anthropic`; any chat model with tool calling works):

```python
from langchain.agents import create_agent
from langchain_ampost import AmpostToolkit

agent = create_agent(
    "anthropic:claude-sonnet-5-5",
    tools=AmpostToolkit().get_tools(),
    system_prompt="You post to social media for the user. Validate every post and ask before publishing.",
)
result = agent.invoke({"messages": [{"role": "user", "content": "Draft a Bluesky post announcing our v2 launch"}]})
print(result["messages"][-1].content)
```

Or bind the tools to a model yourself:

```python
from langchain.chat_models import init_chat_model

llm = init_chat_model("anthropic:claude-sonnet-5-5").bind_tools(AmpostToolkit().get_tools())
```

Each tool also runs on its own:

```python
from langchain_ampost import AmpostValidatePost

validate = AmpostValidatePost()  # AMPOST_API_KEY
print(validate.invoke({"text": "Hello", "targets": [{"platforms": ["bluesky", "threads"]}], "mode": "publish_now"}))
```

## Tools

| Tool | What it does | SDK method |
| ---- | ------------ | ---------- |
| `ampost_list_accounts` | Connected accounts with their health (can they post?) | `accounts.list` |
| `ampost_list_platforms` | Each platform's rules: text length, media, first comment, thread, options schema | `platforms.list` |
| `ampost_validate_post` | Checks a post without creating anything: errors, warnings, media conversion | `posts.validate` |
| `ampost_create_post` | Creates a draft, publishes now, schedules, or adds to the queue | `posts.create` |
| `ampost_publish_post` | Publishes a draft or scheduled post now | `posts.publish` |
| `ampost_get_post` | One post with its result per account (`platformPosts`) | `posts.get` |
| `ampost_list_posts` | Posts filtered by status, platform, platform set or text | `posts.list` |
| `ampost_retry_post` | Publishes again to the accounts that failed | `posts.retry` |
| `ampost_post_analytics` | Views, reach, likes, comments, shares and saves per post and account | `analytics.list_posts` |

`read_only=True` leaves out `ampost_create_post`, `ampost_publish_post` and `ampost_retry_post`.

A post takes `targets` (platform sets and their platforms; X is `twitter`), `text`, `media` (public
URLs; Ampost converts them to each platform's limits), `link_url`, `first_comment`, `thread`,
`media_fit`, per-platform `options` and a `mode`: `draft` (default), `publish_now`, `schedule` (with
`scheduled_for`) or `queue`. Field details are in the [API docs](https://ampost.io/docs?ref=github).

The tool descriptions tell the model to validate a post before creating it and to get the user's
confirmation before anything is published. Publishing is public: for an agent that runs unattended,
use `read_only=True`, a drafts-only API key, or a human-in-the-loop step before
`ampost_create_post`, `ampost_publish_post` and `ampost_retry_post`.

`ampost_create_post`, `ampost_publish_post` and `ampost_retry_post` take an optional `idempotency_key`:
the same key with the same request returns the first result instead of posting twice (kept 24 hours).
Without one, the SDK sends its own key, kept across its automatic retries.

## Results and errors

Every tool returns the API's JSON response as a string. Lists return one page as
`{"data": [...], "pagination": {...}}`; `ampost_list_platforms` returns every platform.

An Ampost API error (bad input, a missing scope, a plan limit, a post that is not yours) is returned
to the model as the tool's output, for example
`Ampost API error 400 CONTENT_TOO_LONG: ...` with its details and request id, so the agent can fix
the post and try again. Set `handle_tool_error=False` on a tool to have it raise `ToolException`
instead. Every error code is listed in [the docs](https://ampost.io/docs/errors?ref=github).

## Async

`ainvoke` uses `ampost.AsyncAmpost`. The toolkit builds one when it creates the clients from an API key;
when you pass only `client=`, async calls run the sync client in a thread.

## Development

```sh
uv sync
uv run pytest            # unit tests and LangChain's standard tool tests, no network
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

## Links

- [Docs page](https://ampost.io/docs/tools/langchain?ref=github) for this package
- [API docs](https://ampost.io/docs?ref=github) and [llms.txt](https://ampost.io/llms.txt?ref=github)
- [MCP server](https://ampost.io/docs/mcp?ref=github), for agents that speak MCP
- [Pricing](https://ampost.io/pricing?ref=github)
- [Facts](https://ampost.io/facts?ref=github): prices, limits and supported networks
- [Python SDK](https://github.com/ampost-io/ampost-python) this package is built on

## License

MIT
