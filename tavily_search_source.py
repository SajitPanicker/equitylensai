"""Tavily search provider used by the web-research subgraph.

This module intentionally contains no LangGraph or UI code.  It normalizes the
official Tavily SDK response into the provider-neutral shape consumed by the
research workflow.
"""

from __future__ import annotations

import os
from urllib.parse import urlparse
from typing import Any, Callable


class TavilySearchError(RuntimeError):
    """A recoverable Tavily configuration or request failure."""


def normalize_search_result(result: dict[str, Any]) -> dict[str, Any]:
    """Normalize one Tavily result without inventing absent metadata."""

    url = str(result.get("url") or "")
    return {
        "title": str(result.get("title") or ""),
        "url": url,
        "domain": result.get("domain") or (urlparse(url).netloc if url else None),
        "content": str(result.get("content") or result.get("snippet") or ""),
        "published_date": result.get("published_date"),
        "source": result.get("source") or result.get("domain"),
        "relevance_score": result.get("score"),
        "raw_content": result.get("raw_content"),
    }


class TavilySearchSource:
    """Small dependency-injected wrapper around ``tavily-python``."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("TAVILY_API_KEY", "")).strip()
        self._client_factory = client_factory or self._default_client_factory
        self._client: Any | None = None

    @staticmethod
    def _default_client_factory(api_key: str) -> Any:
        from tavily import TavilyClient

        return TavilyClient(api_key=api_key)

    @property
    def client(self) -> Any:
        if not self.api_key or self.api_key == "your_tavily_api_key_here":
            raise TavilySearchError("TAVILY_API_KEY is not configured.")
        if self._client is None:
            try:
                self._client = self._client_factory(self.api_key)
            except Exception as error:
                raise TavilySearchError(f"Tavily client initialization failed: {error}") from error
        return self._client

    def search(
        self,
        query: str,
        *,
        search_depth: str = "advanced",
        max_results: int = 5,
        timeout: float = 60,
        include_raw_content: bool | str = False,
        time_range: str | None = None,
        days: int | None = None,
        topic: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search Tavily and return only normalized, provider-supplied fields."""

        if not query.strip():
            return []
        try:
            options: dict[str, Any] = {
                "query": query,
                "search_depth": search_depth,
                "max_results": max_results,
                "timeout": timeout,
            }
            if include_raw_content:
                options["include_raw_content"] = include_raw_content
            if time_range:
                options["time_range"] = time_range
            if days:
                options["days"] = days
            if topic:
                options["topic"] = topic
            response = self.client.search(**options)
            results = response.get("results", []) if isinstance(response, dict) else []
            return [normalize_search_result(item) for item in results if isinstance(item, dict)]
        except TavilySearchError:
            raise
        except (TimeoutError, OSError) as error:
            raise TavilySearchError(f"Tavily search timed out or could not connect: {error}") from error
        except Exception as error:
            raise TavilySearchError(f"Tavily search failed: {error}") from error


def search_tavily(
    query: str,
    *,
    api_key: str | None = None,
    search_depth: str = "advanced",
    max_results: int = 5,
    timeout: float = 60,
) -> list[dict[str, Any]]:
    """Convenience entry point for callers that do not need a retained client."""

    return TavilySearchSource(api_key).search(
        query, search_depth=search_depth, max_results=max_results, timeout=timeout
    )
