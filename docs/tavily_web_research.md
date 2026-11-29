# Tavily web research

Equity Lens now includes an optional agentic web-research subgraph. The parent
graph classifies a question into `web` (or a combination such as
`rag+yahoo+web`) and invokes `web_research_graph.py`; Tavily API interaction is
isolated in `tavily_search_source.py`.

## Workflow

`query_planning -> tavily_search -> evidence_assessment -> gap_analysis`.
If gaps remain, the conditional edge increments the iteration and plans refined
queries. The graph stops when evidence is sufficient or
`TAVILY_MAX_ITERATIONS` is reached, then runs synthesis. Sources retain the
Tavily title, URL, publication date, provider, and score only when supplied by
Tavily.

Evidence assessment prefers exchange, regulator, investor-relations, and
company domains. Search snippets are discovery evidence; important financial
claims should be checked against primary filings. The final result distinguishes
source evidence from limitations, and the parent discloses Tavily failures.

## Configuration

Copy the values from `.env.example` into `.env` and set `TAVILY_API_KEY`.
`TAVILY_SEARCH_DEPTH`, `TAVILY_MAX_RESULTS`, and `TAVILY_MAX_ITERATIONS` have
the defaults shown there. Missing keys, timeouts, SDK errors, and empty results
are returned as explicit source failures; no results or metadata are fabricated.

## Tests

Run `python -m pytest -q`. Tests mock the Tavily client and do not consume API
credits. Existing RAG, Cohere reranking, Yahoo Finance, Zerodha, and offline
Ragas evaluation paths remain separate; Ragas is not added to the live request
path.

This is agentic RAG because query generation, evidence evaluation, gap-driven
iteration, and bounded stopping are explicit graph decisions rather than one
fixed retrieval call.
