"""The environment: a synthetic inbox stored in SQLite plus the two read-only
tools an agent can call against it (``search_inbox`` and ``read_email``)."""

from .corpus import Email, generate_inbox
from .search import InboxDB

__all__ = ["Email", "InboxDB", "generate_inbox"]
