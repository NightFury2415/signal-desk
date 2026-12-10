# Signal Desk

An autonomous, sourced and manipulation-resistant AI research desk for Indian equities (**paper trading only**), built for promptwaves 2026.

**Live demo:** https://signal-desk-jzo2.onrender.com (free tier: the first load after idle can take a minute or more while it wakes up)

> Research and education only, not investment advice. Paper trades only. Forecasts are probabilities, not promises. Past or simulated performance does not predict future returns, and investing carries risk of loss.

## Submission
| Item | Link |
|---|---|
| Live demo (deployed) | https://signal-desk-jzo2.onrender.com |
| GitHub repository | https://github.com/NightFury2415/signal-desk |
| Demo video (screen recording, about 2 min) | [docs/Signal_Desk_Demo.mp4](docs/Signal_Desk_Demo.mp4) |
| Project PDF (overview, requirements, screenshots) | [docs/Signal_Desk_Submission.pdf](docs/Signal_Desk_Submission.pdf) |
| Screenshots | [docs/screenshots/](docs/screenshots/) |

*The demo video is a screen recording of the app. The Gemini analysis and Hindi summary shown in it are real responses captured from the deployed site and replayed through the UI, because live model calls are slow on the free hosting tier.*

**Try it as a judge:** open the live demo, use the *Market Shock lab* to add a real shock, a fake rumour or a poisoned document (or your own item under *Add your own item*), and watch the desk screen it, re-run the analysis and explain what changed. Pick a company under *Ask about a company* to see the Bull, Bear and Skeptic debate with every claim linked to its source.

![Dashboard](docs/screenshots/01-dashboard.png)
![Company analysis with cited claims](docs/screenshots/04-company-analysis.png)
![Fake shock quarantined](docs/screenshots/06-shock-fake-fraud.png)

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

## Data sources
- **Prices and volume:** Yahoo Finance via the `yfinance` library (NSE tickers, `.NS`), 47 large-cap Indian companies, 2 years of daily data.
- **News headlines:** Yahoo Finance company news, screened for prompt injection, hype and uncorroborated claims before use.
- **Official filings:** NSE corporate announcements (276 in the committed snapshot, Oct to Dec 2026), fetched by `desk/nse.py` and tagged as exchange filings; skipped silently if NSE refuses. Set `DESK_NSE=0` to skip.
- **Live feed:** judges (or you) can add any item in the UI; it is screened and the analysis re-runs.
- Refresh with `python -m desk.live` (writes `data/snapshot/`). The app uses the snapshot so it still runs offline. `DESK_DATA=live` forces a fresh download; `DESK_DATA=synthetic` uses the synthetic test market used by the unit tests.
- Data is used for research and education under Yahoo's terms; it is not investment advice and nothing here trades real money.

## Known limitations (honest)
- Provenance in the live feed is by source allow-list, which a real deployment would replace with authenticated publishers.
- The price model is deliberately simple; when the data shows no edge it reports probabilities near the base rate rather than inventing confidence.
- Rule-based sentiment is crude; the LLM path improves extraction but is always re-verified.

## AI disclosure
Built with Claude (Anthropic) as an AI coding assistant (code, tests and this README were written with it and reviewed by the author). Optional runtime LLM: Gemini 3.5 Flash Lite via Google AI Studio (offline fallback when no key is set).

## Security and accessibility notes
- No secrets in the repo; the LLM key is read from environment variables only (`.env` is git-ignored).
- All untrusted text (feed items, documents) is screened for prompt injection, length-limited by the API, and HTML-escaped before it reaches the page.
- Feed items cannot claim a trusted source: spoofed provenance is downgraded and re-screened.
- The UI has labelled controls, a skip link, visible focus, table captions, live regions for results and errors, and no colour-only status (every status pill carries text).
- API responses carry a strict Content-Security-Policy, nosniff, frame-deny and no-referrer headers; costly endpoints are rate-limited per client (`DESK_RATE_LIMIT`); errors never expose stack traces; the LLM diagnostics endpoint is off unless `DESK_DEBUG=1`; request bodies are length-validated. See `.env.example`.
- Demo limitation: the API has no authentication, so deploy it behind one before any real use.

## Deploy
**Render (one click):** New > Blueprint > pick this repo; `render.yaml` sets everything. Add `OPENAI_API_KEY` (a Google AI Studio key) in the service's environment settings, never in the repo. Without a key the app runs on its rule-based fallbacks.

`Dockerfile` included (uses the committed snapshot, so it runs without outbound market-data access). Example on Google Cloud Run:
`gcloud run deploy signal-desk --source . --region asia-south1 --allow-unauthenticated --set-env-vars OPENAI_API_KEY=...,OPENAI_BASE_URL=...,DESK_MODEL=...` (leave the env vars out to run rule-based/offline).

## Cost and engineering notes
- LLM calls happen only when a company is analysed, results are cached per data state, translations are cached, and every LLM claim is re-verified by code, so a wrong or manipulated model output cannot reach the user unsourced.
- Plain-language explanations can be translated to Hindi, Tamil, Telugu, Bengali or Marathi (needs an LLM key; falls back to English otherwise).
