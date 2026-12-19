"""Stock research agent for NSE stocks, built with LangChain and a local Ollama model."""
import time
import yfinance as yf
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import ToolCallLimitMiddleware, wrap_tool_call, ToolRetryMiddleware

MODEL = "qwen3.5:9b"
RISK_FREE = 0.06  # assumed annual safe rate
COST = 0.001      # assumed 0.1% cost per trade

class DataFetchError(Exception):
    """Yahoo returned no price data."""


@wrap_tool_call
def log_tool_calls(request, handler):
    call = request.tool_call
    start = time.time()
    try:
        return handler(request)          # this is the tool actually running
    finally:
        print(f"  [tool] {call['name']} {call['args']} -> {time.time() - start:.1f}s")
    

def build_agent():
    """Build a stock research agent for NSE stocks."""

    return create_agent(
        model=ChatOllama(model=MODEL, temperature=0, reasoning=False),
        tools=[get_return, get_risk, backtest_sma, find_ticker],
        system_prompt=(
            "You are a stock research assistant for Indian markets. "
            "Get every number from your tools. Never estimate or calculate yourself. "
            "No forecasts. Answer in simple words."
            "If several companies match a name, ask the user which one they mean."
            "Use these Yahoo tickers exactly, without adding .NS: "
            "Nifty 50 = ^NSEI, Sensex = ^BSESN. "
            "For gold, use GOLDBEES.NS and say it is a gold ETF, not the spot gold price."
        ),
        checkpointer=InMemorySaver(),
        middleware=[
            ToolRetryMiddleware(
                max_retries=2,
                retry_on=(DataFetchError,),
                initial_delay=1.0,
                backoff_factor=2.0,
                on_failure="continue",
            ),
            ToolCallLimitMiddleware(run_limit=8, exit_behavior="end"),
            log_tool_calls,
            ],
    )

def get_close(ticker: str, period: str):
    """Daily closing prices from Yahoo Finance."""
    close = yf.Ticker(ticker).history(period=period)["Close"].dropna()
    if close.empty:
        raise DataFetchError(f"No price data for {ticker} ({period})")
    return close

# old or popular names that Yahoo search may miss
ALIASES = {"zomato": ("ETERNAL.NS", "Eternal (formerly Zomato)")}

@tool
def find_ticker(company: str) -> dict:
    """Find the Yahoo Finance ticker of an Indian company by name.
    Always use this before other tools when the user gives a company name.

    Args:
        company: company name, e.g. Infosys
    """
    key = company.strip().lower()
    if key in ALIASES:
        ticker, name = ALIASES[key]
        return {"matches": [{"ticker": ticker, "name": name}]}
    quotes = yf.Search(company, max_results=10).quotes
    matches = [
        {"ticker": q["symbol"], "name": q.get("longname") or q.get("shortname")}
        for q in quotes
        if q["symbol"].endswith((".NS", ".BO"))   # NSE or BSE only
    ]
    if not matches:
        return {"error": f"No Indian listing found for {company}"}
    return {"matches": matches}

@tool
def get_return(ticker: str, period: str = "1y") -> dict:
    """Get the percentage price return of a stock over a period.

    Args:
        ticker: Yahoo Finance symbol. NSE stocks end in .NS, e.g. RELIANCE.NS
        period: one of 1mo, 3mo, 6mo, 1y, 5y
    """
    close = get_close(ticker, period)
    if close.empty:
        return {"error": f"No data found for {ticker}"}

    start, end = float(close.iloc[0]), float(close.iloc[-1])
    return {
        "ticker": ticker,
        "period": period,
        "start_price": round(start, 2),
        "end_price": round(end, 2),
        "return_pct": round((end / start - 1) * 100, 2),
    }


@tool
def get_risk(ticker: str, period: str = "1y") -> dict:
    """Get risk metrics for a stock: annualised volatility, maximum drawdown and Sharpe ratio.
    Use this when comparing stocks or judging whether a return was worth the risk.

    Args:
        ticker: Yahoo Finance symbol. NSE stocks end in .NS, e.g. TCS.NS
        period: one of 3mo, 6mo, 1y, 5y
    """
    close = get_close(ticker, period)
    if len(close) < 2:
        return {"error": f"Not enough data for {ticker}"}

    daily = close.pct_change().dropna()
    volatility = daily.std() * 252**0.5
    drawdown = (close / close.cummax() - 1).min()
    sharpe = (daily.mean() * 252 - RISK_FREE) / volatility

    result = {
        "ticker": ticker,
        "period": period,
        "volatility_pct": round(float(volatility) * 100, 2),
        "max_drawdown_pct": round(float(drawdown) * 100, 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "assumed_risk_free_pct": RISK_FREE * 100,
    }
    if sharpe < 0:
        result["warning"] = (
            "Sharpe is negative: do NOT use it to rank stocks. "
            "Compare return, volatility and drawdown separately."
        )
    return result


@tool
def backtest_sma(ticker: str, fast: int = 20, slow: int = 50, period: str = "5y") -> dict:
    """Backtest a moving-average crossover strategy against buy-and-hold.

    Args:
        ticker: Yahoo Finance symbol, e.g. RELIANCE.NS
        fast: short moving average in trading days
        slow: long moving average in trading days, larger than fast
        period: one of 1y, 2y, 5y
    """
    close = get_close(ticker, period)
    if fast >= slow or len(close) <= slow:
        return {"error": "Need fast < slow and more data than the slow window"}

    signal = (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(int)
    position = signal.shift(1).fillna(0)  # act the day AFTER the signal
    daily = close.pct_change().fillna(0)
    trades = position.diff().abs().fillna(0)
    strategy = position * daily - trades * COST

    def summarise(returns):
        equity = (1 + returns).cumprod()
        return {
            "total_return_pct": round(float(equity.iloc[-1] - 1) * 100, 2),
            "max_drawdown_pct": round(float((equity / equity.cummax() - 1).min()) * 100, 2),
        }

    return {
        "ticker": ticker,
        "strategy": summarise(strategy.iloc[slow:]),  # skip the warm-up days
        "buy_and_hold": summarise(daily.iloc[slow:]),
        "trades": int(trades.iloc[slow:].sum()),
    }


def main():
    agent = build_agent()
    config = {"configurable": {"thread_id": "cli"}}

    print("Ask about NSE stocks. Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
        print("\nAgent:", result["messages"][-1].content)


if __name__ == "__main__":
    main()
