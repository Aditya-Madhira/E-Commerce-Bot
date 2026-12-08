"""Groundedness eval of the ADK agent (programmatic checks, no LLM judge).
Per query: did it call the tool? are quoted prices supported by tool output? bolded product names present in
tool output? price limit respected? for out-of-catalogue queries: does it abstain instead of inventing?"""
import asyncio, json, re, sys
sys.path.insert(0, ".")
from google.adk.runners import InMemoryRunner
from google.genai import types
from ecommerce_agent.agent import root_agent

POS = ["I want a beer shampoo", "show me kids track pants under 450 rupees", "a trimmer for men",
       "men's wrist watch under 500 rupees", "something to hang on a window"]
NEG = ["gaming laptop", "PlayStation 5 console", "Sony WH-1000XM5 headphones"]
ABSTAIN = re.compile(r"couldn'?t find|could not find|no (clear |matching |relevant )?(product|result|match)|don'?t have|do not have|not (available|found)|unable|didn'?t find|did not find|unfortunately|no .* in (the|our) (catalogue|catalog)", re.I)
toks = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))

async def ask(runner, q):
    s = await runner.session_service.create_session(app_name="eval", user_id="u")
    calls, results, ans = [], [], ""
    async for ev in runner.run_async(user_id="u", session_id=s.id, new_message=types.Content(role="user", parts=[types.Part(text=q)])):
        calls += [(c.name, dict(c.args or {})) for c in ev.get_function_calls()]
        results += [json.dumps(r.response) for r in ev.get_function_responses()]
        if ev.is_final_response() and ev.content and ev.content.parts: ans = ev.content.parts[0].text or ""
    return calls, "\n".join(results), ans

async def main():
    runner = InMemoryRunner(agent=root_agent, app_name="eval")
    out = []
    for kind, qs in (("pos", POS), ("neg", NEG)):
        for q in qs:
            calls, res, ans = await ask(runner, q)
            names = [m.strip() for m in re.findall(r"\| ([^|]+?) \| (?:Rs|price)", res)]
            prices = {float(x.replace(",", "")) for x in re.findall(r"Rs ([\d,.]+)", res)}
            quoted = [float(x.replace(",", "").rstrip(".")) for x in re.findall(r"(?:Rs\.?|₹)\s*([\d,]+(?:\.\d+)?)", ans)]
            bold = [b for b in re.findall(r"\*\*([^*]+)\*\*", ans) if re.search(r"[A-Za-z]{3}", b) and not re.fullmatch(r"[\d.,\s]*", b)]
            unverified = [b for b in bold if not any(len(toks(b) & toks(n)) >= 0.6 * len(toks(b)) for n in names)]
            m = re.search(r"under (\d+)", q)
            out.append(dict(kind=kind, q=q, tool_calls=len(calls), tool_args=calls[0][1] if calls else None,
                            n_results=len(names), unsupported_prices=[p for p in quoted if p not in prices],
                            over_limit=[p for p in quoted if m and p > float(m.group(1))],
                            unverified_names=unverified, abstained=bool(ABSTAIN.search(ans)), answer=ans))
            print(f"done: {q}", flush=True)
    json.dump(out, open("data/grounding.json", "w"), indent=1)
    n = lambda k, f: sum(f(r) for r in out if r["kind"] == k)
    print(f"\nPOSITIVE queries ({len(POS)})")
    print(f"  called search tool        : {n('pos', lambda r: r['tool_calls'] > 0)}/{len(POS)}")
    print(f"  all quoted prices in tool output: {n('pos', lambda r: not r['unsupported_prices'])}/{len(POS)}")
    print(f"  all named products in tool output: {n('pos', lambda r: not r['unverified_names'])}/{len(POS)}")
    print(f"  price limit respected     : {n('pos', lambda r: not r['over_limit'])}/{len(POS)}")
    print(f"NEGATIVE (not in catalogue) queries ({len(NEG)})")
    print(f"  called search tool        : {n('neg', lambda r: r['tool_calls'] > 0)}/{len(NEG)}")
    print(f"  abstained / said no match : {n('neg', lambda r: r['abstained'])}/{len(NEG)}")
    print(f"  recommended unverified names: {n('neg', lambda r: bool(r['unverified_names']))}/{len(NEG)}")
    for r in out:
        flag = r["unsupported_prices"] or r["over_limit"] or r["unverified_names"] or (r["kind"] == "neg" and not r["abstained"])
        if flag: print(f"\nFLAG [{r['q']}] unsupported={r['unsupported_prices']} over={r['over_limit']} unverified={r['unverified_names']} abstained={r['abstained']}\n  {r['answer'][:300]!r}")
asyncio.run(main())
