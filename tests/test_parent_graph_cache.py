"""Tests for parent-graph cache invalidation when application configuration changes."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import stock_rag_chatbot as chatbot


class ParentGraphCacheTests(TestCase):
    def test_changed_configuration_rebuilds_cached_parent_graph(self) -> None:
        collection = object()
        first_config = SimpleNamespace(embedding_model="embedding", tavily_api_key="old-config")
        second_config = SimpleNamespace(embedding_model="embedding", tavily_api_key="new-config")
        checkpointer = SimpleNamespace(checkpointer=object())
        builds: list[str] = []

        def build_graph(**kwargs):
            config = kwargs["config"]
            builds.append(config.tavily_api_key)
            return {"tavily_api_key": config.tavily_api_key}

        with (
            patch("equitylens_graph.get_sqlite_checkpointer", return_value=checkpointer),
            patch("equitylens_graph.build_equitylens_graph", side_effect=build_graph),
            patch("stock_rag_chatbot.load_embedding_model", return_value=object()),
        ):
            chatbot._get_parent_orchestration_graph.clear()
            first_graph = chatbot._get_parent_orchestration_graph(collection, first_config)
            second_graph = chatbot._get_parent_orchestration_graph(collection, second_config)

        self.assertEqual(first_graph["tavily_api_key"], "old-config")
        self.assertEqual(second_graph["tavily_api_key"], "new-config")
        self.assertEqual(builds, ["old-config", "new-config"])


if __name__ == "__main__":
    import unittest

    unittest.main()
