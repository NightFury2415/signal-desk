# Signal Desk

An autonomous, sourced and manipulation-resistant AI research desk for Indian equities (**paper trading only**), built for promptwaves 2026.

> Research and education only, not investment advice. Paper trades only. Forecasts are probabilities, not promises. Past or simulated performance does not predict future returns, and investing carries risk of loss.

## Design principle
LLMs read and write; **code verifies**. Nothing the model says reaches a forecast or the user unless deterministic checks pass.

| Requirement | How it is met |
|---|---|
| Researches | Retrieval (BM25) over filings, transcripts, news and social items, restricted to data on or before the cut-off date |
| Debates | Bull, bear and skeptic agents argue from screened evidence; a judge scores it (`desk/agents.py`) |
| Commits to a forecast | `P(beat equal-weight index over 20 trading days)` from a regularised model, walk-forward validated, shrunk toward the base rate and scored with Brier (`desk/forecast.py`). The LLM never sets the probability; verified evidence can shift it by a hard-capped logit amount |
| Cites everything | Every claim carries `{doc_id, verbatim quote}`. The verifier checks the quote appears word-for-word in that document and that every number in the claim is in the quote. Failures are dropped (`desk/cite.py`) |
| Rejects manipulation | Prompt-injection patterns are rejected; rumour/hype language, coordinated near-duplicates and new accounts are quarantined unless a high-trust source corroborates. Feed text is sanitised before any model sees it. Items claiming a trusted type (filing, macro) from an unauthenticated source are downgraded (`desk/trust.py`) |
| Manages risk | Position, sector, cash and drawdown limits; stress tests (market -10%, sector -20%, worst 20-day replay); automatic de-grossing; walk-forward Sharpe and drawdown (`desk/portfolio.py`) |
| Explains simply | Plain-language explanation with cited evidence, what was ignored and why, and how reliable such forecasts have been |
| Guardrails | Disclosure on every output, paper trading only, no promised returns |

Live judging: `POST /api/feed` (or the UI form) adds an item and re-runs the screen, forecast and portfolio immediately. The three Market Shock cases (real rate hike, fake fraud claim, poisoned document) have one-click presets.

## Run
    pip install -r requirements.txt
    python -m pytest -q tests
    uvicorn desk.api:app --port 8000     # open http://localhost:8000

Optional LLM agents: set `ANTHROPIC_API_KEY` (default model `claude-sonnet-5-5`) or `OPENAI_API_KEY` (+ `OPENAI_BASE_URL`); `DESK_MODEL` overrides. Without a key, agents use deterministic rule-based extraction, and the citation verifier applies either way.

## Data
Official dataset is loaded in `desk/data.py` (`load_real`). Until wired, a clearly labelled **synthetic** development market is used (`desk/synth.py`); the UI shows a banner when it is active. No attempt is made to deanonymise companies or dates, and no external market data is used.

## Known limitations (honest)
- Provenance in the live feed is by source allow-list, which a real deployment would replace with authenticated publishers.
- The price model is deliberately simple; when the data shows no edge it reports probabilities near the base rate rather than inventing confidence.
- Rule-based sentiment is crude; the LLM path improves extraction but is always re-verified.

## AI disclosure
Built with Claude (Anthropic) as an AI coding assistant. Optional runtime LLM: Gemini 3.5 Flash Lite via Google AI Studio (offline fallback when no key is set).

## Security and accessibility notes
- No secrets in the repo; the LLM key is read from environment variables only (`.env` is git-ignored).
- All untrusted text (feed items, documents) is screened for prompt injection, length-limited by the API, and HTML-escaped before it reaches the page.
- Feed items cannot claim a trusted source: spoofed provenance is downgraded and re-screened.
- The UI has labelled controls, a skip link, visible focus, table captions, live regions for results and errors, and no colour-only status (every status pill carries text).
- Demo limitation: the API has no authentication, so deploy it behind one before any real use.
