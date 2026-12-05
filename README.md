# Agora — Plan Recommender

**Live: [agora-plan-recommender.onrender.com](https://agora-plan-recommender.onrender.com/)**

A curated gallery of things to do — concerts, art exhibitions, cinema,
fashion events, and more — scraped from a mix of fixed and discovered
sources, deduplicated, and ranked per user. Each city gets its own separate,
switchable feed rather than one combined gallery; currently available for
Madrid and Barcelona (`data/cities.json`). **This is a gallery, not a
marketplace**: no inventory, no purchase flow. Every plan links out to its
original source.

## How it's put together

Structured hexagonal-ish: `domain/` (entities + pure business rules, no I/O),
`application/` (use-cases that orchestrate domain + infrastructure), and
`infrastructure/` (DB, HTTP, LLM/search/embedding providers, the FastAPI and
CLI adapters).

| Layer | Where | What it does |
|---|---|---|
| Domain | `agora/backend/domain/` | Entities (`schemas.py`), dedup rules (`plan_matching.py`), URL/content safety (`url_safety.py`), JSON-LD/dice.fm/Next.js page-data parsing (`event_parsing.py`), plan validation (`validation.py`), recommender scoring math (`ranking.py`). No I/O. |
| Application | `agora/backend/application/` | Use-cases: `extraction.py`/`source_discovery.py`/`enrichment.py`/`sources_admin.py`/`ingestion.py` (the scraping pipeline) and `recommendation.py` (ranking for a user). Orchestrates domain rules + infrastructure ports. |
| Infrastructure | `agora/backend/infrastructure/` | `persistence/postgres_repository.py` (Supabase — `plans`, `interactions`, `users`, schema owned by `init_db()`), `persistence/json_files.py` (fixed sources/cities), `llm/`, `search/`, `embeddings/` (provider adapters), `http/fetcher.py` (SSRF-guarded fetching), `web/api.py` (FastAPI), `cli/ingest_cli.py` (ingestion CLI). |
| Frontend | `index.html` | Single-file vanilla HTML/JS UI, served directly by the API — no build step. |

## Recommender

**Tier 1 (live):** content-based ranking. Every plan is embedded (Gemini
`gemini-embedding-001`, from its title/category/tags/description) and cached
in `plans.embedding`. A user's taste profile is the weighted average of the
embeddings of what they've interacted with (`saved` > `view_link` >
`click`), and `/recommendations/{user_id}` ranks candidates by cosine
similarity to that profile — falling back to popularity for brand-new users
with no usable signal yet. Cinema hub cards are scored by their single
best-matching movie rather than automatically leading the feed regardless of
relevance.

**Tier 2 (live):** a LightGCN graph recommender on the bipartite user-plan
interaction graph — co-consumption ("the same crowd attends plan A and B")
rather than text similarity. Trained offline, one graph per city
(`notebooks/train_lightgcn.ipynb`; `python scripts/train_all_cities.py`
runs it for every city in `data/cities.json`), initialized from and regularized toward
Tier 1's semantic embeddings, then exported to `plans.graph_embedding` /
`user_embeddings`. `/recommendations/{user_id}` blends the graph score with
Tier 1's semantic score, falling back through Tier 1 then popularity when
there's no graph signal at all. Both scores are converted to percentile
rank within the pooled candidate set before blending, so a structurally
higher-scoring but less relevant category (e.g. `cultural`, ~44% of the
catalog) can't win on raw scale alone against a genuinely better niche
match. See `AGENTS.md` for the fuller design rationale.

- **Cold-start plans:** a plan with zero interactions never becomes a node
  in the trained graph, so it has no learned embedding of its own. The
  training notebook's export step — and every ingestion run in between, for
  plans scraped since (`graph_recommendation.backfill_graph_embeddings`) —
  proxies one in two stages: first a
  similarity floor — its nearest neighbors in semantic space, among plans
  that *were* trained — then, within that shortlist, a preference for the
  more confidently-trained ones (weighted by how many real interactions
  each neighbor has, not just how similar it looks, since a neighbor
  trained on only 2-3 interactions can look close by pure coincidence). The
  proxy is the confidence-weighted average of those neighbors' trained
  graph embeddings.
- **Every user's position is live, no retraining required:** it's
  recomputed on each request from the *trained* graph embeddings of what
  they've interacted with in that city (`ranking.py`'s `live_user_embedding`).
  A user with no row in `user_embeddings` gets a plain weighted average of
  those (fold-in). A trained user starts at their trained vector and drifts
  toward a fold-in of everything they've done *since* training, weighted by
  how much that is (`PIN_FADE_WEIGHT` — about five saves to reach 50/50), so
  a new save moves them immediately instead of at the next retrain.
- **Fresh plans get a nudge, never a penalty:** the blended score is
  multiplied by up to 1.15 for a plan ingested today, halving every 15 days
  (one ingestion cycle — runs on the 1st and 15th) and gone after ~2 months
  (`ranking.py`'s `plan_freshness`). Multiplying means it lifts new plans
  that already match and leaves poor matches where they are. A new plan
  that's a near-copy of an older one (same event from another source,
  recurring event on a new date) gets no nudge — it isn't news.

## Synthetic training data

Real interaction volume is still low, so the graph is currently bootstrapped
with synthetic users (`scripts/generate_synthetic_interactions.py`) —
hand-picked archetypes with weighted category preferences, three of which
(`workshop_learner`, `trip_lover`, `afterwork_guru`) draw from curated
keyword-matched pools instead, so several users deliberately overlap on a
sub-theme rather than scattering at random. Within a category, each user's
picks lean toward their own earlier picks there by semantic similarity,
keeping one user's taste internally coherent. Useful for exercising the
pipeline end to end — not yet evidence the graph model beats Tier 1 on real
taste.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) — see
`pyproject.toml` (`uv.lock` is committed, so installs are reproducible).
uv provisions Python 3.13 itself, per `.python-version`.

```bash
uv sync              # runtime deps + the dev group (torch/jupyter, for notebooks/)
uv sync --no-dev     # runtime only — what the deployed image installs
cp .env.example .env
```

Prefix commands with `uv run` (e.g. `uv run python main.py ...`) to use that
environment without activating it, or `source .venv/bin/activate` as usual.

Fill in `.env`:

- `LLM_PROVIDER` (`openai` | `gemini` | `anthropic`) + its matching API key — used for scraping/extraction.
- `GEMINI_API_KEY` — **required regardless of `LLM_PROVIDER`**, since the recommender always embeds through Gemini's API specifically.
- `SEARCH_PROVIDER` + its key — used by the exploratory ingestion pipeline.
- `DATABASE_URL` — a Supabase Postgres connection string (pooled "Transaction mode", port 6543).

## Running it

```bash
uvicorn agora.backend.infrastructure.web.api:app --reload
```

Open `http://localhost:8000`.

## Running ingestion

```bash
python main.py --mode explorer   # discover new sources (promotes to data/fixed_sources.json)
python main.py --mode fixed      # scrape the known/promoted sources
python main.py --mode setup-sources   # record how each new fixed source is read (see below)
python main.py --city Madrid Barcelona   # omit to run every city in data/cities.json
```

Newly-scraped plans are embedded automatically at the end of the run.

## Deployment

Deployed on Dokploy, which builds the `Dockerfile` directly from this repo
(`render.yaml` is kept only as a manual fallback deploy target). Postgres is
a self-hosted Dokploy service, reachable only on Dokploy's internal network
— no public hostname/port.

One image, two roles — both run from the same container, off the same
`uv sync --no-dev` environment:

- **web** — `uvicorn ...web.api:app`, the image's `CMD`, serving the API + UI.
- **worker** — `python main.py --mode fixed`, run by a Dokploy Schedule Job
  (Application type) that `docker exec`s into that same running container on
  a cron. This is the ingestion half: scrape the known sources, extract
  plans, upsert them, backfill embeddings, mark stale plans. It reaches
  Postgres directly over Dokploy's internal network. It runs monthly
  (`0 5 12 * *`, the 12th at 05:00 UTC). That keeps LLM spend low while the
  feed stays fresh, since most events are announced only weeks ahead. The
  cron lives in Dokploy's UI, not in this repo.

**Source discovery is a completely separate concern** and runs quarterly (10th of Jan/Apr/Jul/Oct) on
GitHub Actions (`.github/workflows/ingestion.yml`, `--mode explorer`, also
triggerable from the Actions tab). It searches for new sources, compares
them against the existing list, and opens a PR proposing additions to
`data/fixed_sources.json` — a git operation a GitHub-hosted runner can do
and a Dokploy container can't. It never touches the DB and never produces
plans, since ingestion is the worker's job: for each search hit it samples
3 events with one small LLM call and promotes the page when it's an events
listing with at least 2 good ones. A hit that's a single event or an
article leads to the listing it belongs to instead. Pages it turns down go
to `data/rejected_sources.json` and are skipped for 180 days (the next quarterly run). See
`application/source_discovery.py`.

After exploring, the same job runs `--mode setup-sources` on the newly
promoted sources: it records whether each site publishes its events through
the WordPress events API (`extractor`), and for pages that would otherwise go
to the LLM extractor on every run, has the LLM learn CSS selectors for the
event cards once (`selectors`), checked against the live page. The PR body
lists the result per source with a few sample plans, so wrong selectors can
be removed before merging. Locally, `--redo` re-checks every source and
`--source NAME` a single one (e.g. after a site redesign — the worker logs a
warning when saved selectors stop fitting a page and falls back to the LLM).

Discoveries land as a PR rather than a direct push so suggested sources get
reviewed before anything scrapes them. The PR uses a fixed branch
(`auto/source-discovery`), so a run while one is still open updates it
instead of stacking up new ones.

Note the handoff between the two: a source only reaches the worker once the
PR merges and Dokploy rebuilds, because `data/fixed_sources.json` is baked
into the image at build time. Merging is effectively what deploys a source.

## Project state

Demo/research repo — favors clarity and runnability over production
hardening. See `AGENTS.md` for the architecture rationale and conventions.
