import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from rag_graph import build_rag_graph


class QuarterlyRagFilteringTests(unittest.TestCase):
    def build(self, retrieval_runner):
        return build_rag_graph(
            collection=Mock(),
            model=object(),
            config=SimpleNamespace(top_k=4),
            retrieval_runner=retrieval_runner,
            client_provider=Mock(return_value=object()),
            answer_runner=Mock(return_value="unused"),
            defer_answer=True,
        )

    def test_quarterly_question_prefers_quarterly_metadata(self):
        quarterly = [{"text": "Q2 revenue was reported.", "metadata": {"company": "Infosys", "fiscal_year": "FY2027", "quarter": "Q2"}}]
        calls = []

        def retrieve(question, collection, model, top_k, filters=None):
            calls.append(filters)
            return quarterly if filters.get("quarter") else []

        result = self.build(retrieve).invoke({"question": "Analyse the latest quarterly results"})
        self.assertEqual(calls[0]["quarter"], ["Q1", "Q2", "Q3", "Q4"])
        self.assertTrue(result["quarterly_evidence_available"])
        self.assertEqual(result["document_evidence"][0]["metadata"]["evidence_role"], "quarterly_result")

    def test_annual_fallback_is_marked_supplementary(self):
        annual = [{"text": "Annual risk discussion.", "metadata": {"company": "Infosys", "fiscal_year": "FY2026", "quarter": "FY"}}]

        def retrieve(question, collection, model, top_k, filters=None):
            return [] if filters.get("quarter") else annual

        result = self.build(retrieve).invoke({"question": "Analyse the latest quarterly results"})
        self.assertFalse(result["quarterly_evidence_available"])
        self.assertIn("supplementary only", result["quarterly_limitation"])
        self.assertEqual(result["document_evidence"][0]["metadata"]["evidence_role"], "supplementary_annual")
