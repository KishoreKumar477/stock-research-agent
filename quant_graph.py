import datetime
import json
import os
import re
import sys
from pathlib import Path
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from app import MODEL, DataFetchError, backtest_sma, get_return, get_risk

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False, num_ctx=8192)

ALLOWED = {1.0, 5.0, 20.0, 50.0}   # periods and moving-average windows named in the prompt
MAX_ATTEMPTS = 2
OUTPUT_DIR = Path(__file__).parent / "output"


class State(TypedDict):
    ticker: str
    data: dict
    draft: str
    problems: list[str]
    attempts: int


def fetch(state: State) -> dict:
    ticker = state["ticker"]
    return {
        "data": {
            "return": get_return.invoke({"ticker": ticker, "period": "1y"}),
            "risk": get_risk.invoke({"ticker": ticker, "period": "1y"}),
            "backtest": backtest_sma.invoke({"ticker": ticker, "period": "5y"}),
        }
    }


def draft(state: State) -> dict:
    print(f"  [draft] attempt {state.get('attempts', 0) + 1}")
    prompt = (
        f"Write a short stock report (under 120 words) for {state['ticker']}. "
        "Use only the figures in the JSON below, copied exactly. "
        "Do not calculate new numbers, and give no forecasts or advice. "
        "If the Sharpe ratio is negative, do not rank by it. "
        "Cover: the 1-year return, the risk (volatility and maximum drawdown), "
        "and whether the 20/50 crossover beat buy-and-hold.\n\n"
        + json.dumps(state["data"], indent=2)
    )
    if state.get("problems"):
        prompt += (
            "\n\nYour previous draft had these problems:\n- "
            + "\n- ".join(state["problems"])
            + f"\n\nPrevious draft:\n{state['draft']}\n\n"
            "Rewrite the report and fix every problem."
        )

    text = llm.invoke(prompt).content

    if os.environ.get("FORCE_ERROR") and not state.get("problems"):
        text += " It also rose 99.9% in March."   # test hook: simulate a bad first draft

    return {"draft": text, "attempts": state.get("attempts", 0) + 1}


def numbers_in_text(text):
    found = set()
    for token in re.findall(r"\d[\d,]*\.?\d*", text):
        found.add(round(abs(float(token.replace(",", "").rstrip("."))), 4))
    return found


def numbers_in_data(value):
    if isinstance(value, dict):
        found = set()
        for v in value.values():
            found |= numbers_in_data(v)
        return found
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {round(abs(float(value)), 4)}
    return set()


def verify(state: State) -> dict:
    allowed = numbers_in_data(state["data"]) | ALLOWED
    unknown = sorted(n for n in numbers_in_text(state["draft"]) if n not in allowed)
    problems = [f"number not in the data: {n:g}" for n in unknown]
    print("  [verify]", problems)
    return {"problems": problems}


def route(state: State) -> str:
    if not state["problems"]:
        return "done"
    if state["attempts"] >= MAX_ATTEMPTS:
        return "give_up"
    return "redraft"


builder = StateGraph(State)
builder.add_node("fetch", fetch)
builder.add_node("draft", draft)
builder.add_node("verify", verify)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "draft")
builder.add_edge("draft", "verify")
builder.add_conditional_edges(
    "verify", route, {"done": END, "give_up": END, "redraft": "draft"}
)
graph = builder.compile()


def save_report(result: dict) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    today = datetime.date.today().isoformat()
    if result["problems"]:
        status = "UNVERIFIED: " + "; ".join(result["problems"])
    else:
        status = "VERIFIED (every figure matches the data)"

    path = OUTPUT_DIR / f"{result['ticker']}_{today}.md"
    path.write_text(
        f"# {result['ticker']} research report\n\n"
        f"Generated: {today}  \nStatus: {status}\n\n"
        f"{result['draft']}\n\n"
        "## Data used\n\n```json\n"
        f"{json.dumps(result['data'], indent=2)}\n```\n\n"
        "_Learning project, not investment advice._\n"
    )
    return path


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "TCS.NS"
    try:
        result = graph.invoke({"ticker": ticker})
    except DataFetchError as error:
        sys.exit(f"Could not build a report: {error}")

    print(result["draft"])
    print("\nattempts:", result["attempts"], "| problems:", result["problems"])
    print("saved:", save_report(result))