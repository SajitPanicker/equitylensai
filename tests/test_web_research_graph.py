import unittest
from datetime import date
from threading import Lock
from time import sleep

from web_research_graph import assess_evidence, build_web_research_graph, plan_queries, research_requirements


class FakeSource:
    def __init__(self):
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append(query)
        return [{"title": "Primary filing", "url": "https://www.nseindia.com/x", "content": "A sufficiently long verified disclosure about the company results and reporting period.", "published_date": "2026-01-01", "source": "nseindia.com", "relevance_score": 0.9}]


class WebResearchGraphTests(unittest.TestCase):
    def test_plan_queries_uses_injected_current_date_and_freshness_window(self):
        queries = plan_queries(
            "Analyse the latest quarterly results and recent business risks",
            "Example Co",
            "EXM",
            current_date=date(2030, 6, 15),
            freshness_days=30,
        )
        joined = " ".join(queries)
        self.assertIn("2030-06-15", joined)
        self.assertIn("last 30 days", joined)
        self.assertNotIn("October 2023", joined)

    def test_latest_reporting_period_is_resolved_without_inventing_a_period(self):
        queries = plan_queries(
            "Analyse the latest quarterly results",
            "Example Co",
            "EXM",
            current_date=date(2030, 6, 15),
            latest_reporting_period="Q1 FY2031",
        )
        self.assertTrue(any("latest available reporting period Q1 FY2031" in query for query in queries))

    def test_stale_model_dates_are_filtered_for_latest_requests(self):
        class Source:
            def __init__(self):
                self.calls = []

            def search(self, query, **kwargs):
                self.calls.append(query)
                return []

        source = Source()
        result = build_web_research_graph(
            search_source=source,
            query_planner=lambda *args, **kwargs: ["Example Co results October 2023"],
            max_iterations=1,
        ).invoke({
            "question": "Analyse the latest quarterly results",
            "company_name": "Example Co",
            "ticker": "EXM",
            "retrieval_date": "2030-06-15",
        })
        self.assertTrue(source.calls)
        self.assertTrue(all("2023" not in query for query in source.calls))
        self.assertTrue(any("2030-06-15" in query for query in source.calls))
        self.assertEqual(result["retrieval_date"], "2030-06-15")

    def test_publication_date_and_reporting_period_are_separate(self):
        result = assess_evidence(
            "latest quarterly results",
            [{
                "title": "Quarterly filing",
                "url": "https://example.com/results",
                "content": "Q1 FY2031 quarterly results revenue and profit.",
                "reporting_period": "Q1 FY2031",
                "published_date": "2030-06-10",
            }],
            retrieval_date=date(2030, 6, 15),
        )
        metadata = result["evidence"][0]["metadata"]
        self.assertEqual(metadata["reporting_period"], "Q1 FY2031")
        self.assertEqual(metadata["published_date"], "2030-06-10")
        self.assertTrue(result["requirement_assessment"]["source_freshness"]["satisfied"])

    def test_planner_generates_natural_language_requirement_queries(self):
        queries = plan_queries(
            "Analyse the latest quarterly results and recent business risks in financial news",
            "Infosys",
            "INFY",
        )
        self.assertGreaterEqual(len(queries), 3)
        self.assertTrue(any("quarterly results" in query for query in queries))
        self.assertTrue(any("official" in query for query in queries))
        self.assertTrue(any("recent business risks" in query for query in queries))
        self.assertTrue(all(not query.startswith("{") for query in queries))
        self.assertEqual(
            research_requirements("Analyse the latest quarterly results and recent business risks in financial news"),
            {
                "quarterly_results": True,
                "recent_risk_news": True,
                "primary_source_confirmation": True,
                "source_freshness": True,
            },
        )

    def test_announcement_queries_target_official_sources(self):
        queries = plan_queries(
            "Find the latest Laurus Labs announcement",
            "Laurus Labs",
            "LAURUSLABS.NS",
            current_date=date(2026, 12, 6),
        )
        self.assertTrue(any("official NSE BSE investor relations" in query for query in queries))

    def test_successful_research_and_sources(self):
        source = FakeSource()
        result = build_web_research_graph(search_source=source, max_iterations=3).invoke({"question": "latest results", "company_name": "Infosys", "ticker": "INFY"})
        self.assertEqual(result["iteration"], 0)
        self.assertIn("Primary filing", result["sources"][0]["title"])
        self.assertFalse(result["is_error"])

    def test_iteration_is_bounded(self):
        class EmptySource:
            def search(self, query, **kwargs):
                return []

        result = build_web_research_graph(search_source=EmptySource(), max_iterations=2).invoke({"question": "missing evidence"})
        self.assertEqual(result["iteration"], 1)
        self.assertTrue(result["gaps"])

    def test_injected_nodes_are_used(self):
        source = FakeSource()
        result = build_web_research_graph(
            search_source=source,
            query_planner=lambda *args, **kwargs: ["refined query"],
            evidence_assessor=lambda question, results: {"sufficient": True, "evidence": [{"text": "evidence", "metadata": {"url": "https://example.com"}}]},
            synthesizer=lambda question, evidence, gaps: "synthesized",
        ).invoke({"question": "question"})
        self.assertEqual(source.calls, ["refined query"])
        self.assertEqual(result["answer"], "synthesized")

    def test_partial_query_failures_preserve_successful_results(self):
        class PartialSource:
            def __init__(self):
                self.calls = []

            def search(self, query, **kwargs):
                self.calls.append(query)
                if query == "bad query":
                    raise RuntimeError("temporary failure")
                return [{
                    "title": "Quarterly results",
                    "url": "https://www.nseindia.com/results",
                    "content": "Q2 quarterly results revenue and profit reported for the period.",
                    "published_date": "2026-01-01",
                    "source": "nseindia.com",
                    "raw_content": "Original quarterly filing content.",
                }]

        source = PartialSource()
        result = build_web_research_graph(
            search_source=source,
            query_planner=lambda *args, **kwargs: ["bad query", "good query"],
            max_iterations=1,
        ).invoke({"question": "quarterly results"})
        self.assertCountEqual(source.calls, ["bad query", "good query"])
        self.assertEqual(result["search_attempts"], 2)
        self.assertEqual(len(result["search_results"]), 1)
        self.assertEqual(len(result["query_errors"]), 1)
        self.assertEqual(result["sources"][0]["url"], "https://www.nseindia.com/results")

    def test_missing_required_evidence_is_not_sufficient(self):
        result = build_web_research_graph(
            search_source=FakeSource(),
            query_planner=lambda *args, **kwargs: ["risk query"],
            max_iterations=1,
        ).invoke({"question": "latest quarterly results and recent business risks"})
        self.assertFalse(result["sufficient"])
        self.assertIn("quarterly_results", result["requirement_assessment"])
        self.assertTrue(result["gaps"])

    def test_search_queries_run_concurrently_with_at_most_four_workers(self):
        class ConcurrentSource:
            def __init__(self):
                self.lock = Lock()
                self.active = 0
                self.max_active = 0
                self.calls = []

            def search(self, query, **kwargs):
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                    self.calls.append(query)
                sleep(0.03)
                with self.lock:
                    self.active -= 1
                return [{
                    "title": query,
                    "url": f"https://www.nseindia.com/{query.replace(' ', '-')}",
                    "content": "Q2 quarterly results revenue and profit reported for the period.",
                    "published_date": "2026-11-01",
                    "source": "nseindia.com",
                    "raw_content": "Original filing content",
                }]

        source = ConcurrentSource()
        queries = [f"query {index}" for index in range(6)]
        result = build_web_research_graph(
            search_source=source,
            query_planner=lambda *args, **kwargs: queries,
            max_iterations=1,
            max_workers=4,
        ).invoke({"question": "quarterly results"})

        self.assertGreater(source.max_active, 1)
        self.assertLessEqual(source.max_active, 4)
        self.assertEqual(result["search_attempts"], 6)
        self.assertEqual([item["title"] for item in result["search_results"]], queries)
        self.assertEqual(result["search_results"][0]["raw_content"], "Original filing content")

    def test_duplicate_queries_are_skipped_but_refined_query_runs(self):
        class Source:
            def __init__(self):
                self.calls = []

            def search(self, query, **kwargs):
                self.calls.append(query)
                return [{
                    "title": query,
                    "url": f"https://www.nseindia.com/{len(self.calls)}",
                    "content": "Q2 quarterly results revenue and profit reported for the period.",
                    "published_date": "2026-01-01",
                    "source": "nseindia.com",
                }]

        source = Source()

        def planner(question, company, ticker, *, refined=False, gaps=None):
            return ["same query", "new refined query"] if refined else ["same query"]

        result = build_web_research_graph(
            search_source=source,
            query_planner=planner,
            max_iterations=2,
        ).invoke({"question": "quarterly results"})

        self.assertCountEqual(source.calls, ["same query", "new refined query"])
        self.assertEqual(result["total_search_attempts"], 2)
        self.assertIn("same query", result["skipped_queries"])
        self.assertIn("new refined query", result["executed_queries"])

    def test_missing_and_stale_publication_dates_remain_unsatisfied_for_freshness(self):
        base = {
            "title": "Quarterly result",
            "url": "https://www.nseindia.com/result",
            "content": "Q2 quarterly results revenue and profit reported for the period.",
            "source": "nseindia.com",
        }
        missing = assess_evidence("quarterly results", [{**base, "published_date": None}])
        stale = assess_evidence("quarterly results", [{**base, "published_date": "2020-01-01"}])
        self.assertFalse(missing["requirement_assessment"]["source_freshness"]["satisfied"])
        self.assertIn("parseable publication date", missing["requirement_assessment"]["source_freshness"]["reason"])
        self.assertFalse(stale["requirement_assessment"]["source_freshness"]["satisfied"])
        self.assertIn("older", stale["requirement_assessment"]["source_freshness"]["reason"])

    def test_research_stops_after_no_new_query_can_be_executed(self):
        source = FakeSource()
        result = build_web_research_graph(
            search_source=source,
            query_planner=lambda *args, **kwargs: ["same query"],
            max_iterations=3,
        ).invoke({"question": "quarterly results"})
        self.assertEqual(len(source.calls), 2)
        self.assertEqual(result["total_search_attempts"], 2)
        self.assertEqual(result["iteration"], 2)
        self.assertGreaterEqual(len(result["skipped_queries"]), 2)

    def test_freshness_refinement_is_targeted_and_not_repeated(self):
        class EmptySource:
            def __init__(self):
                self.calls = []

            def search(self, query, **kwargs):
                self.calls.append(query)
                return []

        source = EmptySource()
        result = build_web_research_graph(
            search_source=source,
            query_planner=lambda *args, **kwargs: ["same quarterly results query"],
            max_iterations=3,
        ).invoke({
            "question": "latest quarterly results",
            "company_name": "Example Co",
            "ticker": "EXM",
            "retrieval_date": "2030-06-15",
        })
        self.assertEqual(len(source.calls), len(set(source.calls)))
        self.assertTrue(any("publication date" in query and "2030-06-15" in query for query in source.calls))
        self.assertFalse(result["new_queries_executed"])

    def test_web_sources_include_parent_and_streamlit_fields(self):
        result = build_web_research_graph(
            search_source=FakeSource(),
            max_iterations=1,
        ).invoke({"question": "latest results"})
        source = result["sources"][0]
        self.assertEqual(source["label"], "Primary filing")
        self.assertIn("company results", source["snippet"])
        self.assertEqual(source["source_url"], "https://www.nseindia.com/x")
