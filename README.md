# fplbot

**Live app: <https://fpl-bot-five.vercel.app>**

Fantasy Premier League helper with two front ends on one engine:

- **FplBot web UI** (`fplbot web`): look up a team, get transfer suggestions for the next
  gameweek, with a plain-English explanation. Works on phones. No FPL login.
- **Command-line bot** (`fplbot plan` / `run`): plans your own team, and can submit transfers
  and the lineup. It runs in dry-run mode until you turn submitting on.

Suggestions come from a model. They are not guarantees.

## How it works

```
 ingest  ──►  project  ──►  optimise  ──►  explain (web)  or  judge + execute (CLI)
 FPL API      points per    transfers, XI,
 + results    player/GW     captain, roll
```

1. **Ingest.** Reads the official FPL API (prices, fixtures, injuries, xG, xA, DefCon) and
   match results with betting odds from football-data.co.uk.
2. **Project.** Estimates expected points per player per gameweek. Expected minutes weigh
   recent matches more (`model.minutes.recency_decay` / `recency_blend`). Team attack and defence
   ratings come from a time-decayed Poisson model fitted to goals, xG and odds-implied goals.
3. **Optimise.** An integer program picks transfers over the next few gameweeks within the
   budget, squad shape and 3-per-club rules. Banked free transfers are part of the model, so
   rolling a transfer is one of its choices.
4. **Explain or judge.** In the web UI an LLM explains the engine's options; it never picks
   or re-ranks them. The CLI has a separate optional judge that chooses among solver plans.
5. **Execute (CLI only).** Sends the transfers and lineup to FPL. Dry run by default.

## Web UI

```bash
pip install -e ".[web]"
cp .env.example .env     # add OPENAI_API_KEY for AI explanations (optional)
fplbot web               # http://127.0.0.1:8000
```

To try it on a phone on the same Wi-Fi, run `fplbot web --host 0.0.0.0` and open
`http://<your-computer's-IP>:8000`. While it runs like this, anyone on that network can use
the app and your OpenAI key.

**Using it**

1. Enter a mini-league ID and search by name, or enter a team ID. Both numbers are in the
   address bar on fantasy.premierleague.com (the FPL app doesn't show them). The device
   remembers your team, and "Copy league link" shares the league with friends.
2. Your squad loads. Tap a player for their card: recent matches, expected points and where
   they come from (including DefCon), and next opponents. Switch to "Pick players to sell"
   to force specific players out.
3. Set free transfers, bank, chip and whether -4 hits are allowed.
4. The results screen shows up to three transfer options (plus keeping your squad when you
   haven't picked anyone to sell), line-up, formation and captain changes, before/after
   pitches and the explanation.

**Data and limits**

- Squad, bank, chips, free transfers and selling prices are rebuilt from FPL's public
  endpoints. Transfers made since the last deadline aren't visible: edit free transfers and
  bank yourself. Compare the rebuilt numbers with the FPL app if something looks off.
- Expected minutes weigh recent matches more heavily, but still can't see late team news.
  Check it before the deadline.

**AI explanation**

- One call per suggestion to OpenAI (`gpt-6-luna`; override with `FPLBOT_EXPLAIN_MODEL`).
  Without `OPENAI_API_KEY`, or if the reply fails its checks, you get a templated summary.
- Player and projection data is sent. Fantasy team and manager names are not.
- Calls are stored with OpenAI and appended to `data/logs/ai.jsonl`.
- Set a spend limit on the key before sharing the app.

## Deploying (Vercel)

Production is <https://fpl-bot-five.vercel.app>, deployed from `main`. Vercel runs the FastAPI app directly (`[tool.vercel]` in `pyproject.toml`, Python 3.12).
Import the repo and set:

| Variable | Value |
|---|---|
| `OPENAI_API_KEY` | for AI explanations (set a budget in OpenAI) |

Never add the `FPL_*` login values: the web app doesn't need them. Anyone with the link can use
the app and spend the OpenAI key.

On Vercel, caches live in memory per instance and files in `/tmp`, so both are temporary.
CI (`.github/workflows/ci.yml`) runs the tests, a JavaScript syntax check and gitleaks on pull
requests; Vercel's Git integration builds previews for branches and production from `main`.

## Command-line bot

```bash
pip install -e ".[judge,dev]"
cp .env.example .env     # add your FPL team id and refresh token
fplbot ingest            # take a data snapshot
fplbot draft             # best £100m squad for the next gameweek
fplbot plan              # transfer plan for your current team
fplbot run --force       # the full weekly job (dry run)
```

To get your refresh token, log in at https://fantasy.premierleague.com/ and open DevTools.
Copy `refresh_token` from the localStorage entry that starts with `oidc.user:`. The bot
rotates the token and writes the new one back to `.env` on each use.

| Option | What it does |
|---|---|
| `plan --sell NAME` | Force a squad player out this gameweek (repeatable) |
| `--offline latest` | Run on the newest saved snapshot, with no network calls |
| `--offline tests/fixtures` | Run on synthetic data (`python tests/make_fixture.py` first) |
| `fplbot backtest` | Score past gameweeks: our projections vs FPL's expected points |
| `--profile bot` | Use `.env.bot` and a separate decision history, for a second team |

Settings live in `config.yaml`: planning horizon, free-transfer value, hits allowed, the
optional judge and `execute.dry_run`.

`fplbot run` is safe to call often. It always takes a snapshot, but it only makes a decision
in the hours before a deadline, and at most once per gameweek. Scheduling it is still an open
question.

## Status

- Command line: login, selling prices, payloads, draft and plan work against the live API
  (dry run). Live submission hasn't been used.
- Projections beat FPL's own expected points on average error in a backtest of past
  gameweeks. That is not true of every gameweek or every measure.
- Web UI: deployed on Vercel (link above).
- Chips: the web UI offers all four. Free Hit is solved for one gameweek only, and the CLI
  solver doesn't model the squad reverting afterwards.
- Not yet: price-change timing. Open bugs are listed in `HANDOFF.md`.

See `HANDOFF.md` for the project's current state, and `docs/research/report.md` for the
research and roadmap.

## Stretch goals (v2 or later)

- **Custom points predictor.** Our own predictor for player points, beyond the current
  expected-points model, judged against it with `fplbot backtest`.
- **Maths page** in the web UI explaining how the projections work.
- **AI second opinion,** only once its choice and its wording can be checked against each other.
- **Easier team lookup,** for example reading a screenshot of a squad.

## Project layout

```
fplbot/data/       FPL client, login, snapshot store
fplbot/model/      team strength, odds, expected points
fplbot/optimize/   transfer and lineup solver
fplbot/judge/      optional CLI judge
fplbot/execute/    transfer and lineup submission
fplbot/eval/       backtest
fplbot/web/        web API (FastAPI) and static page
tests/             test suite
```

## Tests

```bash
python tests/make_fixture.py && pytest -q
```
