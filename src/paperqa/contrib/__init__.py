from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .retraction import LANDMARK_RETRACTED_DOIS, RetractionFilter, is_retracted_doi
    from .zotero import ZoteroDB

__all__ = [
    "LANDMARK_RETRACTED_DOIS",
    "RetractionFilter",
    "ZoteroDB",
    "is_retracted_doi",
]


def __getattr__(name: str) -> Any:
    if name in {"LANDMARK_RETRACTED_DOIS", "RetractionFilter", "is_retracted_doi"}:
        from . import retraction

        return getattr(retraction, name)
    if name == "ZoteroDB":
        from . import zotero

        return getattr(zotero, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
