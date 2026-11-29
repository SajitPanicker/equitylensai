import unittest
from unittest.mock import Mock

from tavily_search_source import TavilySearchError, TavilySearchSource


class TavilySearchSourceTests(unittest.TestCase):
    def test_missing_key_is_explicit(self):
        with self.assertRaises(TavilySearchError):
            TavilySearchSource("").search("query")

    def test_initialization_and_normalization(self):
        client = Mock()
        client.search.return_value = {"results": [{"title": "A", "url": "https://x", "content": "Evidence", "score": 0.9}]}
        source = TavilySearchSource("key", client_factory=lambda _: client)
        result = source.search("query", search_depth="advanced", max_results=2)
        self.assertEqual(result[0]["title"], "A")
        self.assertEqual(result[0]["relevance_score"], 0.9)
        self.assertEqual(result[0]["domain"], "x")
        client.search.assert_called_once_with(query="query", search_depth="advanced", max_results=2, timeout=60)

    def test_api_error_is_wrapped(self):
        client = Mock()
        client.search.side_effect = TimeoutError("timed out")
        with self.assertRaises(TavilySearchError):
            TavilySearchSource("key", client_factory=lambda _: client).search("query")

    def test_original_content_and_freshness_options_are_forwarded(self):
        client = Mock()
        client.search.return_value = {"results": []}
        TavilySearchSource("key", client_factory=lambda _: client).search(
            "recent risks", include_raw_content="markdown", days=90, topic="news"
        )
        client.search.assert_called_once_with(
            query="recent risks",
            search_depth="advanced",
            max_results=5,
            timeout=60,
            include_raw_content="markdown",
            days=90,
            topic="news",
        )
