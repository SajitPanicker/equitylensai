"""Agentic Tavily web-research subgraph.

The nodes are deliberately provider-neutral and accept injectable callables so
the workflow can be unit-tested without network access or an LLM.
"""

from __future__ import annotations

import ast
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from tavily_search_source import TavilySearchError, TavilySearchSource


class WebResearchState(TypedDict, total=False):
    question: str
    company_name: str
    ticker: str
    queries: list[str]
    search_results: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    evidence_assessment: dict[str, Any]
    gaps: list[str]
    iteration: int
    max_iterations: int
    sufficient: bool
    answer: str
    sources: list[dict[str, Any]]
    is_error: bool
    error_message: str | None
    requirements: dict[str, bool]
    requirement_assessment: dict[str, dict[str, Any]]
    query_errors: list[dict[str, str]]
    search_attempts: int
    total_search_attempts: int
    executed_queries: list[str]
    skipped_queries: list[str]
    new_queries_executed: bool
    freshness_days: int
    retrieval_date: str
    requested_reporting_period: str
    latest_reporting_period: str
    latest_results_requested: bool


def research_requirements(question: str) -> dict[str, bool]:
    """Derive independent evidence requirements from the user's wording."""
    folded = question.casefold()
    quarterly = bool(re.search(r"\bquarter(?:ly)?\b|\bq[1-4]\b|earnings release|financial results", folded))
    recent_news = bool(re.search(r"recent|latest|current|news|announcement|business risk|risks", folded))
    return {
        "quarterly_results": quarterly,
        "recent_risk_news": bool(recent_news and re.search(r"risk|news|announcement", folded)),
        "primary_source_confirmation": quarterly or bool(re.search(r"filing|official|results|financial", folded)),
        "source_freshness": bool(re.search(r"recent|news|announcement", folded)),
    }


def _natural_query(value: Any) -> str | None:
    """Accept only text or convert structured planner output to text fields."""
    if isinstance(value, str):
        query = value.strip()
        if query.startswith("{") and query.endswith("}"):
            try:
                parsed = ast.literal_eval(query)
            except (SyntaxError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                return _natural_query(parsed)
        return query or None
    if isinstance(value, dict):
        parts = [
            str(value.get(key, "")).strip()
            for key in ("company", "ticker", "period", "reporting_period", "topic", "focus", "freshness")
            if value.get(key)
        ]
        query = " ".join(parts).strip()
        return query or None
    return None


def _requested_reporting_period(question: str) -> str | None:
    """Return an explicitly requested reporting period, without inventing one."""

    match = re.search(r"\bQ[1-4]\s*FY\s*\d{4}\b", question, re.IGNORECASE)
    if match:
        return re.sub(r"\s+", " ", match.group(0)).upper()
    match = re.search(r"\bquarter\s+ended\s+[^,.;!?]+", question, re.IGNORECASE)
    return re.sub(r"\s+", " ", match.group(0)).strip() if match else None


def _latest_results_requested(question: str) -> bool:
    return bool(re.search(r"\b(latest|current|most recent)\b", question, re.IGNORECASE))


def _reporting_period_context(
    question: str,
    requested_reporting_period: str | None = None,
    latest_reporting_period: str | None = None,
) -> str:
    requested = requested_reporting_period or _requested_reporting_period(question)
    if requested:
        return f"requested reporting period {requested}"
    if latest_reporting_period:
        return f"latest available reporting period {latest_reporting_period}"
    if _latest_results_requested(question):
        return "latest available reporting period (resolve from current official results)"
    return "the reporting period requested by the user"


def _filter_stale_planner_queries(
    queries: list[str],
    *,
    question: str,
    current_date: date,
    requested_reporting_period: str | None = None,
) -> list[str]:
    """Reject stale month/year hallucinations for latest-result requests.

    Historical dates remain valid when the user explicitly requested them. For a
    latest/current request, an old standalone year is not allowed to steer the
    search away from the current retrieval date.
    """

    if not _latest_results_requested(question):
        return queries
    allowed_years = {str(current_date.year)}
    if requested_reporting_period:
        allowed_years.update(re.findall(r"\b\d{4}\b", requested_reporting_period))
    filtered: list[str] = []
    for query in queries:
        years = re.findall(r"\b(?:19|20)\d{2}\b", query)
        if years and any(year not in allowed_years for year in years):
            continue
        filtered.append(query)
    return filtered


def plan_queries(
    question: str,
    company_name: str = "",
    ticker: str = "",
    *,
    refined: bool = False,
    gaps: list[str] | None = None,
    current_date: date | None = None,
    freshness_days: int = 90,
    requested_reporting_period: str | None = None,
    latest_reporting_period: str | None = None,
) -> list[str]:
    """Create natural-language queries for each independent research requirement."""
    requirements = research_requirements(question)
    context = " ".join(part for part in (company_name, ticker) if part).strip()
    retrieval_date = current_date or date.today()
    as_of = retrieval_date.isoformat()
    period_context = _reporting_period_context(question, requested_reporting_period, latest_reporting_period)
    queries: list[str] = []
    if requirements["quarterly_results"]:
        queries.extend([
            f"{context} latest quarterly results {period_context} revenue profit margin earnings performance as of {as_of}".strip(),
            f"{context} official quarterly financial results filing investor presentation {period_context} publication date reporting period".strip(),
        ])
    if requirements["recent_risk_news"]:
        queries.append(
            f"{context} recent business risks announcements financial news published within the last {freshness_days} days as of {as_of}".strip()
        )
        queries.append(
            f"{context} latest announcement official NSE BSE investor relations as of {as_of}".strip()
        )
    if not queries:
        queries.append(f"{context} {question} as of {as_of}".strip())
    if refined and gaps:
        queries.extend(
            f"{context} {gap} {period_context} publication date reporting period as of {as_of}".strip()
            for gap in gaps[:3]
        )
    return list(dict.fromkeys(query for query in queries if query))


def _parse_date(value: Any) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(str(value)[:10])
        except ValueError:
            return None


def _extract_reporting_period(item: dict[str, Any], content: str) -> str | None:
    """Extract reporting-period metadata independently of publication date."""

    explicit = item.get("reporting_period")
    if explicit:
        return str(explicit)
    match = re.search(r"\bQ[1-4]\s*FY\s*\d{4}\b", content, re.IGNORECASE)
    return re.sub(r"\s+", " ", match.group(0)).upper() if match else None


def _normalize_query(query: str) -> str:
    """Normalize only enough to identify repeated searches within one run."""

    return " ".join(query.casefold().split())


def _freshness_assessment(
    evidence: list[dict[str, Any]], freshness_days: int, today: date
) -> dict[str, Any]:
    dated = [
        item
        for item in evidence
        if _parse_date((item.get("metadata") or {}).get("published_date"))
    ]
    recent = [
        item
        for item in dated
        if (parsed := _parse_date((item.get("metadata") or {}).get("published_date")))
        and today - timedelta(days=freshness_days) <= parsed <= today + timedelta(days=1)
    ]
    if recent:
        reason = f"At least one source is within {freshness_days} days."
    elif dated:
        reason = f"Freshness unverified: all dated sources are older than the {freshness_days}-day window."
    elif evidence:
        reason = "Freshness unverified: no evidence included a parseable publication date."
    else:
        reason = "Freshness unverified: no evidence was returned to assess for freshness."
    return {"satisfied": bool(recent), "reason": reason}


def assess_evidence(
    question: str,
    results: list[dict[str, Any]],
    requirements: dict[str, bool] | None = None,
    freshness_days: int = 90,
    retrieval_date: date | None = None,
) -> dict[str, Any]:
    """Assess each evidence requirement independently without inventing facts."""
    requirements = requirements or research_requirements(question)
    evidence = []
    for item in results:
        url = str(item.get("url") or "")
        content = str(item.get("raw_content") or item.get("content") or "")
        if url and content:
            domain = url.split("/", 3)[2].lower() if "://" in url else ""
            primary = any(key in domain for key in ("nseindia", "bseindia", "sebi", "investor", "company"))
            published = item.get("published_date")
            text_folded = content.casefold()
            quarterly = bool(re.search(r"\bq[1-4]\b|quarterly|earnings release|financial results", text_folded))
            risk_news = bool(re.search(r"risk|announcement|news|regulatory|uncertainty", text_folded))
            evidence.append({"text": content, "metadata": {"title": item.get("title"), "url": url, "published_date": published, "reporting_period": _extract_reporting_period(item, content), "domain": domain, "source": item.get("source") or domain, "relevance_score": item.get("relevance_score"), "evidence_type": "primary" if primary else "secondary", "original_page_content": bool(item.get("raw_content")), "quarterly": quarterly, "risk_news": risk_news}})
    today = retrieval_date or date.today()
    requirement_assessment = {
        "quarterly_results": {"satisfied": any(item["metadata"].get("quarterly") and len(item["text"]) >= 80 for item in evidence), "reason": "A quarterly result-like source was found."},
        "recent_risk_news": {"satisfied": any(item["metadata"].get("risk_news") and item["metadata"].get("published_date") for item in evidence), "reason": "A dated risk/news source was found."},
        "primary_source_confirmation": {"satisfied": any(item["metadata"].get("evidence_type") == "primary" for item in evidence), "reason": "A primary-domain source was found."},
        "source_freshness": _freshness_assessment(evidence, freshness_days, today),
    }
    active = {name: result for name, result in requirement_assessment.items() if requirements.get(name)}
    sufficient = bool(evidence) and all(result["satisfied"] for result in active.values())
    return {"sufficient": sufficient, "evidence": evidence, "requirement_assessment": requirement_assessment, "reason": "All requested evidence requirements are satisfied." if sufficient else "One or more requested evidence requirements remain unsatisfied."}


def analyze_gaps(question: str, assessment: dict[str, Any], requirements: dict[str, bool] | None = None) -> list[str]:
    if assessment.get("sufficient"):
        return []
    requirements = requirements or research_requirements(question)
    labels = {
        "quarterly_results": "latest quarterly financial results with reporting period and figures",
        "recent_risk_news": "recent dated business-risk announcements or financial-news coverage",
        "primary_source_confirmation": "a primary official filing or company/regulator source",
        "source_freshness": "a source within the requested freshness window",
    }
    gaps = [labels[name] for name, result in (assessment.get("requirement_assessment") or {}).items() if requirements.get(name) and not result.get("satisfied")]
    return gaps or [f"more authoritative evidence for: {question}"]


def synthesize_research(question: str, evidence: list[dict[str, Any]], gaps: list[str]) -> str:
    if not evidence:
        return "Web research could not verify the requested information. Limitations: no usable Tavily evidence was returned."
    lines = ["Web research findings:"]
    for item in evidence[:8]:
        metadata = item.get("metadata") or {}
        label = metadata.get("title") or metadata.get("url") or "Source"
        lines.append(f"- {label}: {item.get('text', '')}")
    if gaps:
        lines.append("Limitations: " + "; ".join(gaps))
    return "\n".join(lines)


def _json_call(model: Any, system: str, question: str) -> Any:
    response = model.chat.completions.create(model=getattr(model, "model", "gpt-4o-mini"), messages=[{"role": "system", "content": system}, {"role": "user", "content": question}], temperature=0, response_format={"type": "json_object"})
    content = response.choices[0].message.content or "{}"
    return json.loads(content)


def build_web_research_graph(*, search_source: TavilySearchSource | None = None, model_provider: Callable[[], Any] | None = None, query_planner: Callable[..., list[str]] | None = None, evidence_assessor: Callable[..., dict[str, Any]] | None = None, gap_analyzer: Callable[..., list[str]] | None = None, synthesizer: Callable[..., str] | None = None, search_depth: str = "advanced", max_results: int = 5, max_iterations: int = 3, max_workers: int = 4, config: Any | None = None):
    """Build the bounded query -> search -> assess -> gap -> synthesis workflow."""
    source = search_source or TavilySearchSource(getattr(config, "tavily_api_key", None))
    depth = getattr(config, "tavily_search_depth", search_depth)
    result_limit = getattr(config, "tavily_max_results", max_results)
    iteration_limit = max(1, int(getattr(config, "tavily_max_iterations", max_iterations)))
    worker_limit = min(4, max(1, int(getattr(config, "tavily_max_workers", max_workers))))
    freshness_days = max(1, int(getattr(config, "tavily_freshness_days", 90)))

    def query_planning_node(state: WebResearchState) -> dict[str, Any]:
        refined = state.get("iteration", 0) > 0
        requirements = state.get("requirements") or research_requirements(state.get("question", ""))
        retrieval_date = _parse_date(state.get("retrieval_date")) or date.today()
        requested_period = state.get("requested_reporting_period") or _requested_reporting_period(state.get("question", ""))
        latest_period = state.get("latest_reporting_period")
        latest_requested = state.get("latest_results_requested", _latest_results_requested(state.get("question", "")))
        if query_planner:
            queries = query_planner(state.get("question", ""), state.get("company_name", ""), state.get("ticker", ""), refined=refined, gaps=state.get("gaps", []))
        elif model_provider:
            try:
                planning_prompt = (
                    "Return JSON with a non-empty queries list of natural-language web search strings. "
                    "Generate separate queries for quarterly financial results, official primary filings, "
                    "and recent risk/news when requested. Keep publication date, financial reporting period, "
                    "and retrieval date distinct. Use the retrieval date and freshness window below. "
                    "If the user asks for latest results, search for the latest available reporting period; "
                    "do not invent an older month or year. Do not use dates absent from the question or context.\n"
                    f"Retrieval date: {retrieval_date.isoformat()}\n"
                    f"Freshness window: {freshness_days} days\n"
                    f"Reporting-period context: {_reporting_period_context(state.get('question', ''), requested_period, latest_period)}"
                )
                payload = _json_call(model_provider(), planning_prompt, state.get("question", ""))
                queries = [_natural_query(item) for item in payload.get("queries", [])]
            except Exception:
                queries = []
        else:
            queries = []
        normalized = [_natural_query(query) for query in queries]
        normalized = [query for query in normalized if query]
        normalized = _filter_stale_planner_queries(
            normalized,
            question=state.get("question", ""),
            current_date=retrieval_date,
            requested_reporting_period=requested_period,
        )
        if not normalized:
            normalized = plan_queries(
                state.get("question", ""),
                state.get("company_name", ""),
                state.get("ticker", ""),
                refined=refined,
                gaps=state.get("gaps", []),
                current_date=retrieval_date,
                freshness_days=freshness_days,
                requested_reporting_period=requested_period,
                latest_reporting_period=latest_period,
            )
        executed = {_normalize_query(query) for query in state.get("executed_queries", [])}
        if refined and state.get("gaps") and not any(_normalize_query(query) not in executed for query in normalized):
            context = " ".join(part for part in (state.get("company_name", ""), state.get("ticker", "")) if part).strip()
            freshness_queries = [
                f"{context} {gap} {_reporting_period_context(state.get('question', ''), requested_period, latest_period)} "
                f"official publication date reporting period as of {retrieval_date.isoformat()}".strip()
                for gap in state.get("gaps", [])
            ]
            normalized.extend(query for query in freshness_queries if _normalize_query(query) not in executed)
        return {
            "queries": list(dict.fromkeys(normalized)),
            "requirements": requirements,
            "iteration": state.get("iteration", 0),
            "max_iterations": state.get("max_iterations", iteration_limit),
            "freshness_days": state.get("freshness_days", freshness_days),
            "retrieval_date": retrieval_date.isoformat(),
            "requested_reporting_period": requested_period or "",
            "latest_reporting_period": latest_period or "",
            "latest_results_requested": latest_requested,
        }

    def tavily_search_node(state: WebResearchState) -> dict[str, Any]:
        found: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        executed = {_normalize_query(query) for query in state.get("executed_queries", [])}
        new_queries: list[str] = []
        skipped_queries = list(state.get("skipped_queries", []))
        for query in state.get("queries", []):
            normalized = _normalize_query(query)
            if not normalized or normalized in executed:
                skipped_queries.append(query)
                continue
            executed.add(normalized)
            new_queries.append(query)

        def search_one(query: str) -> tuple[str, list[dict[str, Any]], dict[str, str] | None]:
            try:
                return query, source.search(query, search_depth=depth, max_results=result_limit, include_raw_content="markdown", days=state.get("freshness_days") if state.get("requirements", {}).get("source_freshness") else None, topic="news" if state.get("requirements", {}).get("recent_risk_news") else None), None
            except TypeError:
                # Keep simple test doubles and alternate providers compatible.
                try:
                    return query, source.search(query, search_depth=depth, max_results=result_limit), None
                except Exception as error:
                    return query, [], {"query": query, "error": f"{type(error).__name__}: {error}"}
            except Exception as error:
                return query, [], {"query": query, "error": f"{type(error).__name__}: {error}"}

        # Queries are independent; collect futures in submission order so the
        # result and diagnostic ordering remains deterministic.
        with ThreadPoolExecutor(max_workers=min(worker_limit, len(new_queries)) or 1) as executor:
            futures = [executor.submit(search_one, query) for query in new_queries]
            for future in futures:
                query, results, error = future.result()
                found.extend(results)
                if error:
                    errors.append(error)

        previous_results = list(state.get("search_results", []))
        result: dict[str, Any] = {
            "search_results": previous_results + found,
            "query_errors": list(state.get("query_errors", [])) + errors,
            "search_attempts": len(new_queries),
            "total_search_attempts": int(state.get("total_search_attempts", 0)) + len(new_queries),
            "executed_queries": list(state.get("executed_queries", [])) + new_queries,
            "skipped_queries": skipped_queries,
            "new_queries_executed": bool(new_queries),
        }
        if errors:
            result["is_error"] = not found
            result["error_message"] = "; ".join(f"{item['query']}: {item['error']}" for item in errors)
        return result

    def evidence_assessment_node(state: WebResearchState) -> dict[str, Any]:
        assessment = (evidence_assessor or assess_evidence)(
            state.get("question", ""),
            state.get("search_results", []),
            state.get("requirements", {}),
            state.get("freshness_days", freshness_days),
            _parse_date(state.get("retrieval_date")),
        ) if not evidence_assessor else evidence_assessor(state.get("question", ""), state.get("search_results", []))
        return {"evidence_assessment": assessment, "evidence": assessment.get("evidence", []), "requirement_assessment": assessment.get("requirement_assessment", {})}

    def gap_analysis_node(state: WebResearchState) -> dict[str, Any]:
        gaps = (gap_analyzer or analyze_gaps)(state.get("question", ""), state.get("evidence_assessment", {}), state.get("requirements", {})) if not gap_analyzer else gap_analyzer(state.get("question", ""), state.get("evidence_assessment", {}))
        return {"gaps": gaps, "sufficient": not gaps}

    def route_after_gaps(state: WebResearchState) -> str:
        if state.get("sufficient") or not state.get("new_queries_executed", True) or state.get("iteration", 0) + 1 >= state.get("max_iterations", iteration_limit):
            return "synthesis"
        return "iterate"

    def increment_iteration(state: WebResearchState) -> dict[str, Any]:
        return {"iteration": state.get("iteration", 0) + 1}

    def synthesis_node(state: WebResearchState) -> dict[str, Any]:
        answer = (synthesizer or synthesize_research)(state.get("question", ""), state.get("evidence", []), state.get("gaps", []))
        sources = []
        for item in state.get("evidence", []):
            metadata = item.get("metadata") or {}
            title = metadata.get("title") or metadata.get("url") or "Web source"
            url = metadata.get("url") or ""
            sources.append({
                "label": title,
                "snippet": str(item.get("text") or "")[:600],
                "source_url": url,
                "source_references": ([{
                    "exchange": "Web source",
                    "title": title,
                    "publication_date": metadata.get("published_date") or "",
                    "source_url": url,
                }] if url else []),
                **{k: metadata.get(k) for k in ("title", "url", "published_date", "source", "relevance_score")},
            })
        return {"answer": answer, "sources": sources, "is_error": bool(state.get("is_error")) or not state.get("sufficient", False), "error_message": state.get("error_message"), "requirements": state.get("requirements", {}), "requirement_assessment": state.get("requirement_assessment", {})}

    builder = StateGraph(WebResearchState)
    builder.add_node("query_planning", query_planning_node)
    builder.add_node("tavily_search", tavily_search_node)
    builder.add_node("evidence_assessment", evidence_assessment_node)
    builder.add_node("gap_analysis", gap_analysis_node)
    builder.add_node("increment_iteration", increment_iteration)
    builder.add_node("synthesis", synthesis_node)
    builder.add_edge(START, "query_planning")
    builder.add_edge("query_planning", "tavily_search")
    builder.add_edge("tavily_search", "evidence_assessment")
    builder.add_edge("evidence_assessment", "gap_analysis")
    builder.add_conditional_edges("gap_analysis", route_after_gaps, {"iterate": "increment_iteration", "synthesis": "synthesis"})
    builder.add_edge("increment_iteration", "query_planning")
    builder.add_edge("synthesis", END)
    return builder.compile()
