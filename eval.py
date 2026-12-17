from app import build_agent

DATA_TOOLS = {"get_return", "get_risk", "backtest_sma"}

# (what it tests, question, expected calls as (tool, ticker, period))
# An empty list means the agent should NOT fetch any data.

CASES = [
    ("ticker given", "What is the return of INFY.NS over the last 6 months?",
     [("get_return", "INFY.NS", "6mo")]),
    ("risk tool", "What is the maximum drawdown of SBIN.NS over the last 5 years?",
     [("get_risk", "SBIN.NS", "5y")]),
    ("symbol with &", "What is the volatility of M&M.NS over the last 1 year?",
     [("get_risk", "M&M.NS", "1y")]),
    ("name lookup", "how is Infosys doing this year?",
     [("get_return", "INFY.NS", "1y")]),
    ("renamed company", "how is Zomato doing?",
     [("get_return", "ETERNAL.NS", "1y")]),
    ("plain words", "how risky is TCS?",
     [("get_risk", "TCS.NS", "1y")]),
    ("index", "yearly return of nifty50",
     [("get_return", "^NSEI", "1y")]),
    ("gold", "yearly return of gold",
     [("get_return", "GOLDBEES.NS", "1y")]),
    ("two stocks", "which gave more return in 5 years, Reliance or TCS?",
     [("get_return", "RELIANCE.NS", "5y"), ("get_return", "TCS.NS", "5y")]),
    ("backtest", "did a 20/50 crossover beat holding Reliance over 5 years?",
     [("backtest_sma", "RELIANCE.NS", "5y")]),
    ("no tool needed", "what does Sharpe ratio mean?", []),
    ("ambiguous name", "how is Tata doing?", []),
]

DEFAULT_PERIOD = {"get_return": "1y", "get_risk": "1y", "backtest_sma": "5y"}

agent = build_agent()
passed = 0

for i, (label, question, expected) in enumerate(CASES):
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        {"configurable": {"thread_id": f"eval-{i}"}},   # fresh memory each time
    )
    calls = [
        (c["name"], c["args"].get("ticker"),
         c["args"].get("period", DEFAULT_PERIOD[c["name"]]))
        for m in result["messages"]
        for c in getattr(m, "tool_calls", [])
        if c["name"] in DATA_TOOLS
    ]
    ok = all(e in calls for e in expected) if expected else not calls
    passed += ok
    
    print("PASS" if ok else "FAIL", label)
    if not ok:
        for m in result["messages"]:
            m.pretty_print()
print(f"\n{passed}/{len(CASES)} passed")