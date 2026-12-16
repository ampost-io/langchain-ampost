"""LangChain tools for the Ampost API: https://ampost.io/docs?ref=github"""

from importlib.metadata import PackageNotFoundError, version

from .toolkit import READ_ONLY_TOOLS, WRITE_TOOLS, AmpostToolkit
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
)

try:
    __version__ = version("langchain-ampost")
except PackageNotFoundError:  # pragma: no cover - only when run from a source tree
    __version__ = "0.0.0"

__all__ = [
    "AmpostToolkit",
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
    "READ_ONLY_TOOLS",
    "WRITE_TOOLS",
    "__version__",
]
