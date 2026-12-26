# Stock Research Agent (NSE)

Ask questions about Indian stocks in plain English. A local LLM (Ollama, `qwen3.5:9b`) uses LangChain to pick Python tools; **the tools do all the arithmetic**, and annual-report questions are answered from the report text, with page sources printed by code.



## What it can do

| Tool | Purpose |
|---|---|
| `find_ticker` | Look up the Yahoo ticker for a company name (with a small alias list for renamed companies) |
| `get_return` | Price return over a period |
| `get_risk` | Volatility, maximum drawdown, Sharpe ratio (with a warning when Sharpe is negative) |
| `backtest_sma` | Moving-average crossover vs buy-and-hold, with trading costs |
| `search_reports` | Search an indexed annual report and return passages with PDF page references |

Example questions:

- `Compare Reliance and TCS risk and return over 1 year`
- `Did a 20/50 crossover beat holding Reliance over 5 years?`
- `How was oil and gas performing, their objective and outlook?` (answered from the annual report)

## How it works

```
question -> agent picks tools -> tools fetch prices / search the report -> answer
                                                      |
                              hybrid search: BM25 keywords + vector similarity,
                              merged with reciprocal rank fusion, top 8 chunks
```

- **Agent:** LangChain `create_agent`, conversation memory (`InMemorySaver`), local model through Ollama.
- **Middleware:** retry with backoff when Yahoo returns no data, a cap of 8 tool calls per question, and a logger that prints each call with its timing.
- **Sources:** the code prints which report pages the agent was shown, so claims can be checked. These are pages the model *read*, not proof that every claim came from them.

## Verified report pipeline (LangGraph)

`python quant_graph.py INFY.NS` builds a short research report as a fixed graph:

`fetch` (return, risk, backtest) -> `draft` (model writes the report) -> `verify` (plain Python checks every number in the draft exists in the data) -> done, or back to `draft` once with the problems listed.

- The loop is capped at two attempts. If the second draft still fails, the report is saved marked `UNVERIFIED` with the problems listed.
- The check catches invented figures, not wrong meanings (a real number attached to the wrong label would pass).
- `FORCE_ERROR=1 python quant_graph.py INFY.NS` adds a made-up sentence to the first draft, to demonstrate the retry.
- Reports are written to `output/` (not in git).

## Annual report search (RAG)

- PyMuPDF text extraction. The report's two-page spreads are split into left and right halves before extraction, so columns from different pages don't mix.
- Chunks of 1000 characters with 150 overlap; each chunk carries `ticker`, `pdf_page` and `side`.
- Embeddings: `nomic-embed-text` through Ollama, stored in Chroma on disk.
- Keyword search: BM25 (`rank-bm25`), merged with the vector results.
- Only **Reliance Industries** is indexed so far. For other companies the tool says no report is available.

## Setup

```bash
ollama pull qwen3.5:9b
ollama pull nomic-embed-text

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Reports (not included in the repo).** Download the Reliance Industries Integrated Annual Report 2025-26 from the company's investor pages (make sure it is *Reliance Industries Limited*, not Reliance Industrial Infrastructure) and save it as:

```
reports/RELIANCE_2025-26.pdf
```

Build the index once (delete `rag/chroma_db` first if you rebuild):

```bash
python -m rag.index
```

Run the agent:

```bash
python app.py
```

## Evaluation

**Tool selection** (`python eval.py`): checks that the agent picks the right tool, ticker and period, and that it declines when it should. First run 8/12; after fixes to the code and to one badly written test case, 12/12.

**Retrieval** (`python -m rag.retrieval_test`): 28 questions, each with a phrase that must appear in the retrieved chunks. The phrases were checked against the report text. 23 cases were used while developing; 5 were held back and only their total is printed.

```bash
MODE=hybrid K=8 python -m rag.retrieval_test
```

| Setup | Development (23) | Held out (5) |
|---|---|---|
| vector, 600-char chunks, K=5 | 16 | 3 |
| vector, 1000-char chunks, K=5 | 20 | 3 |
| vector, 1000-char chunks, K=8 | 20 | 3 |
| hybrid, 1000-char chunks, K=5 | 19 | 4 |
| **hybrid, 1000-char chunks, K=8 (used)** | **23** | **4** |

Findings:

- Smaller chunks (600) were worse once the test set was big enough to show it; a 6-question test had hidden this.
- Neither BM25 nor a larger K helped alone; together they did.
- Several passes are at the edge (rank 6 to 8 of 8), so the result is fragile. Table rows such as `EBITDA margin 79.8%` land in chunks that never name the segment. Adding section headings to chunks is the next planned improvement.

## Backtest result (20/50 crossover, 5 years of data, run 16 Dec 2026)

| Stock | Buy-and-hold return | Crossover return | Buy-and-hold max drawdown | Crossover max drawdown |
|---|---|---|---|---|
| RELIANCE.NS | +21.37% | -1.81% | -27.18% | -25.12% |
| TCS.NS | -13.15% | -23.85% | -53.39% | -33.38% |

The crossover returned less than buy-and-hold on both stocks. It cut the worst fall a lot on TCS, but only slightly on Reliance. The signal is shifted by one day to avoid look-ahead bias.

## What I learned

- **Negative Sharpe ratios can't be ranked.** The model got this wrong until the tool returned a warning. Rules that must hold belong in code, not only in the prompt.
- **Models guess tickers.** Adding `find_ticker` and an alias list fixed most failures; evals caught the rest.
- **A figure's scope matters.** A margin I first read as one business's was for the whole segment. Another AI's summary of the report had a sign error too, so answers were only trusted when found in the report.
- **Long sessions overflow the context window.** Stored search results fill memory; a larger `num_ctx` and shorter history help.
- **Keep code and index in sync.** A rebuilt index with different chunk settings is easy to mislabel; every test run prints the index and mode it used.
- **Measure before keeping a change.** Each retrieval change was compared on the same test set, and ties went to the simpler setup.

## Known limits

- One company is indexed, and 28 test questions are a small sample.
- The model can still add details that are not in the passages (for example, expanding an acronym); check answers against the printed sources.
- Prompt rules reduce errors but do not guarantee them.
- Prices come from Yahoo Finance daily closes; "1 year" means the last 12 months. Backtests assume a 0.1% cost per trade and a 6% risk-free rate, and ignore taxes.

## Project layout

```
app.py                  agent, tools, middleware
eval.py                 tool-selection evals
requirements.txt
rag/
  index.py              load PDF, split, embed, store
  hybrid.py             BM25 + vector search
  retrieval_test.py     retrieval tests
  index_info.py         show which index is in use
  find.py               find a phrase in the index
  validate_cases.py     check candidate test phrases
reports/                (not in git) annual report PDFs
rag/chroma_db/          (not in git) generated index
```