# Stock Research Agent

Ask questions about NSE stocks in plain English. A local LLM (Ollama) picks Python tools through LangChain; the tools do all the arithmetic.

## Demo

![Agent comparing Reliance and TCS](assets/demo.png)

## Tools

- `get_return`: price return over a period
- `get_risk`: volatility, maximum drawdown, Sharpe ratio
- `backtest_sma`: moving-average crossover vs buy-and-hold
- `find_ticker`: find ticker form cmp name
- `Middleware`: a cap of 8 tool calls per question, retry with backoff when Yahoo returns no data, and a logger that prints each call with its timing.

## Run

```bash
ollama pull qwen3.5:9b
pip install -r requirements.txt
python app.py
```

## Result: 20/50 crossover vs buy-and-hold (5 years of data, run on 16 Dec 2026)

| Stock | Buy-and-hold return | Crossover return | Buy-and-hold max drawdown | Crossover max drawdown |
|---|---|---|---|---|
| RELIANCE.NS | +21.37% | -1.81% | -27.18% | -25.12% |
| TCS.NS | -13.15% | -23.85% | -53.39% | -33.38% |

The crossover returned less than buy-and-hold on both stocks. It cut the worst fall a lot on TCS, but only slightly on Reliance.

## What I learned

- When Sharpe ratios are negative, ranking by them can mislead. The model got this wrong until the tool returned a warning.
- The backtest shifts the signal by one day to avoid look-ahead bias.

## Limits

Two stocks, one period, an assumed 0.1% trading cost and 6% risk-free rate, and no taxes. This is a learning project.

