import re

from app import LAST_PASSAGES, LAST_SOURCES, build_agent

# "all": every figure must appear in the answer.
# "any": at least one of these phrases must appear (for 'I don't know' cases).
CASES = [
    {"q": "What were RIL's key consolidated financials in FY 2025-26?",
     "all": ["11,75,919", "95,754"]},
    {"q": "How did Digital Services, Retail and O2C perform on EBITDA in FY 2025-26?",
     "all": ["76,560", "27,034", "60,546"]},
    {"q": "What were key scale and operating metrics for Reliance Retail?",
     "all": ["20,160", "387 million"]},
    {"q": "How did the O2C business perform operationally and financially?",
     "all": ["60,546", "70.9 MMT"]},
    {"q": "What were the highlights of Jio Studios and Media & Entertainment?",
     "all": ["Dhurandhar", "5,842"]},
    {"q": "What is Reliance's renewable energy target for 2030?",
     "all": ["100 GW"]},
    {"q": "What does the report say on workforce and CSR spend?",
     "all": ["4,19,911", "2,248 crore"]},
    {"q": "How was oil and gas performing, what is their objective and outlook?",
     "all": ["10.1%", "6% to 15%"]},
    {"q": "What does Reliance say about its plans for space tourism?",
     "any": ["did not find", "not find", "no mention", "not mention", "not found"]},
    {"q": "Why did TCS's profit change?",
     "any": ["no annual report", "not available", "no report", "cannot find",
             "couldn't find", "did not find", "not find", "indexed"]},
]


def norm(text):
    return re.sub(r"[,\s]", "", text.lower())   # 1,175,919 and 11,75,919 compare equal


agent = build_agent()
passed = 0

for i, case in enumerate(CASES):
    LAST_SOURCES.clear()
    LAST_PASSAGES.clear()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": case["q"]}]},
        {"configurable": {"thread_id": f"answers-{i}"}},   # fresh memory each time
    )
    answer = result["messages"][-1].content
    flat = norm(answer)

    missing = [p for p in case.get("all", []) if norm(p) not in flat]
    refused = (not case.get("any")) or any(norm(p) in flat for p in case["any"])
    ok = not missing and refused
    passed += ok

    print("PASS" if ok else "FAIL", case["q"])
    for p in missing:
        shown = any(norm(p) in norm(t) for t in LAST_PASSAGES)
        print(f"     missing {p!r}:", "shown to the model but not used" if shown else "never retrieved")
    if not refused:
        print("     expected a 'not found' style answer, got:", answer[:200].replace("\n", " "))

print(f"\n{passed}/{len(CASES)} passed")