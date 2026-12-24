# Budget Coach Agent

An AI agent that helps you manage your money. You ask it questions in plain language, such as "can I afford the rest of my move-in list?" or "is my transport spending going up?". It answers by calling tools over your own spending records. It reads before it advises, it never does the arithmetic itself, and it asks you before it saves anything.

It runs on **Claude** or on a **free local model through Ollama**. The tests and the demo use a scripted model, so nothing costs money. You can use it in the terminal or in a web page.

![The web UI: the agent calls tools, then answers, with this month's budgets alongside](docs/web-ui.jpg)

```
you › Can I afford the rest of my move-in list this month?
  → month_summary(month=2026-12)
  → plan_purchases(month=2026-12, category=Home setup)
coach › You have UGX 250,000 left in Home setup (UGX 150,000 of UGX 400,000 spent).
These fit, in list order: Mattress (UGX 180,000), Curtains (UGX 45,000), Extension cable (UGX 25,000), leaving UGX 0.
These don't fit this month: Gas cylinder (UGX 100,000), Saucepans (UGX 40,000), Bedsheets (UGX 50,000), Plates and cups (UGX 20,000).
No price yet for: Doormat.

you › I just paid 12,000 for a boda to town. Record it.
  → add_expense(amount=UGX 12,000, category=Transport, note=Boda to town)
  ? Record UGX 12,000 spent on Transport (Boda to town) on 2026-12-24. OK? [y/N] y
coach › Recorded UGX 12,000 for Transport on 2026-12-24.
```

## How it works

```
question ─► model ─► tool calls ─► validate ─► (ask you, if it writes) ─► run ─► results ─► model ─► … ─► answer
```

- **The loop** ([agent.py](budget_coach/agent.py)) sends the conversation and the tool list to the model. It runs each tool the model asks for and sends the results back. It repeats until the model answers in plain text.
- **The tools** ([tools.py](budget_coach/tools.py)) cover a month summary, a list of entries, a month-by-month comparison, the shopping list, a purchase planner, and four writes: add an expense, add income, set a budget, add a list item.
- **The model is pluggable** ([models/](budget_coach/models/)). The loop works with a provider-neutral conversation. Each provider turns it into its own API format: [Claude](budget_coach/models/claude.py) through the Anthropic SDK, [Ollama](budget_coach/models/ollama.py) over its local HTTP API, and a [scripted model](budget_coach/models/scripted.py) for tests.
- **The web UI** ([web.py](budget_coach/web.py), [index.html](budget_coach/static/index.html)) uses only the standard library and listens on 127.0.0.1 only. The agent loop asks for approval by calling a function. In the web version, that call pauses the worker thread until you press Approve or Decline, so the loop is the same in the terminal and the browser. The page polls for events, renders a safe subset of markdown and escapes everything else. A side panel shows the month's budgets and shopping list.
- **The data** ([store.py](budget_coach/store.py)) is SQLite: entries, budgets per month and category, and a shopping list. New databases start with three months of made-up sample data.

## The rules it keeps

- **Figures come from tools, not from the model.** Language models are unreliable at adding up. Totals, what's left, the daily allowance, and which purchases fit are all computed in code. The model only explains them.
- **Nothing is saved without a yes.** Tools that write are marked as such. The loop shows you exactly what will be saved, for example "Record UGX 12,000 spent on Transport (Boda to town) on 2026-12-24". It runs the tool only if you say yes. If you say no, the model is told that nothing was saved, and it carries on.
- **Every argument is checked before anything runs.** This includes types, categories, month format, and whole positive amounts. Future dates are refused. A bad call goes back to the model as an error it can fix. The person never gets asked to approve an invalid write.
- **Every question has a time limit (5 minutes), and the web page has a Stop button.** Stopping closes the request to the local model, so Ollama stops generating too. A stop that comes while an approval is waiting counts as a no.
- **It says what it can't do.** Asked to delete an entry, it answers in one sentence that it can't, and what it can do instead, rather than trying anyway.
- **A looping model is stopped.** Each question has a limit on tool rounds. When the limit is reached, every outstanding call still gets a result, so the conversation stays valid for the next question.
- **Money is whole shillings in integer columns.** Nothing is rounded by floating point.
- **Each provider gets its own turns back unchanged.** Claude's thinking blocks, for example, are returned exactly as received.
- **It gives budgeting help only,** with no investment or loan advice.

The purchase planner goes down your list in order and takes each item that still fits in what's left of the budget. It skips the ones that don't fit. Items without a price are listed separately, so you know the plan is incomplete.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

budget-coach --demo        # the real tools and loop, with a scripted model; no key needed
budget-coach --web         # the web UI at http://127.0.0.1:8765
pytest -q                  # 48 tests
```

**With a free local model** (nothing leaves your computer):

```bash
brew install ollama && ollama serve        # or the installer from ollama.com
ollama pull qwen3:4b
budget-coach --provider ollama
```

**With Claude:**

```bash
ant auth login             # or: export ANTHROPIC_API_KEY=...
budget-coach --provider claude
```

The default Claude model is `claude-opus-5-5` at medium effort. You can change these with `--model`, `BUDGET_COACH_MODEL` and `BUDGET_COACH_EFFORT`. If a request is declined by a safety check, the API retries it on a fallback model (`fallbacks: "default"`).

Your data is kept in `budget.db` in the current folder. Use `--db` to choose another file.

## Tests

The tests cover the following:

- the tool maths
- argument validation
- the approval gate, both approve and decline
- recovery from a bad tool call
- the tool-round limit
- how each provider shapes its requests and reads replies, using fake clients with no network calls
- the web server: events, approval in the browser, one question at a time, and JSON-only posts
- the demo, run against the real tools

They run on Python 3.10 and later.
