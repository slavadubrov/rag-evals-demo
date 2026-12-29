"""Invented metadata for the SciFact documents, which have none.

The values come from a hash of the document id, so a document always gets the same tenant,
locale and domain. They have nothing to do with its text.
"""

from __future__ import annotations

import hashlib
from typing import Any

TENANTS = ("acme", "globex", "initech")
LOCALES = ("en-US", "en-GB", "de-DE")
DOMAINS = ("biomed", "clinical", "public-health")


def _bucket(doc_id: str, salt: str, options: tuple[str, ...]) -> str:
    h = hashlib.sha1(f"{salt}:{doc_id}".encode(), usedforsecurity=False).digest()
    return options[h[0] % len(options)]


def synthesize(doc_id: str) -> dict[str, Any]:
    return {
        "tenant": _bucket(doc_id, "tenant", TENANTS),
        "locale": _bucket(doc_id, "locale", LOCALES),
        "domain": _bucket(doc_id, "domain", DOMAINS),
    }
