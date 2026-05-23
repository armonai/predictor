import json
import glob
import os
import re

GC_RE = re.compile(r"concede ([\d.]+)/g,.+?concede ([\d.]+)/g")
GS_RE = re.compile(r"Combined scoring ([\d.]+) gpg")

all_legs = []
for path in sorted(glob.glob("history/*_o15.json")):
    d = json.load(open(path))
    for leg in d.get("legs", []):
        verdicts = leg.get("verdicts", [])
        striker = next((v for v in verdicts if v.get("agent") == "Striker"), None)
        streak = next((v for v in verdicts if v.get("agent") == "Streak"), None)
        if not striker or not streak:
            continue
        m_gc = GC_RE.search(striker.get("reasoning", ""))
        m_gs = GS_RE.search(streak.get("reasoning", ""))
        if not m_gc or not m_gs:
            continue
        h_gc = float(m_gc.group(1))
        a_gc = float(m_gc.group(2))
        sum_gs = float(m_gs.group(1))
        all_legs.append({
            "date": d.get("date"),
            "fixture": leg.get("fixture"),
            "league": leg.get("league"),
            "result": leg.get("result"),
            "score": leg.get("score", "-"),
            "h_gc": h_gc,
            "a_gc": a_gc,
            "sum_gc": round(h_gc + a_gc, 2),
            "sum_gs": sum_gs,
            "odds": leg.get("odds"),
            "consensus": leg.get("consensus"),
        })

settled = [x for x in all_legs if x["result"] in ("won", "lost")]
print(f"Total O1.5 settled legs: {len(settled)} (W={sum(1 for x in settled if x['result']=='won')} L={sum(1 for x in settled if x['result']=='lost')})")

print()
print("== ALL LOSING LEGS (sorted by sum_gs) ==")
for x in sorted([s for s in settled if s["result"] == "lost"], key=lambda r: r["sum_gs"]):
    print(f"  sum_gs={x['sum_gs']:.2f}  sum_gc={x['sum_gc']:.2f}  odds={x['odds']}  {x['date']} {x['league'][:18]:18}  {x['fixture'][:38]:38}  {x['score']}")

print()
print("== ALL WINNING LEGS (sorted by sum_gs) ==")
for x in sorted([s for s in settled if s["result"] == "won"], key=lambda r: r["sum_gs"]):
    print(f"  sum_gs={x['sum_gs']:.2f}  sum_gc={x['sum_gc']:.2f}  odds={x['odds']}  {x['date']} {x['league'][:18]:18}  {x['fixture'][:38]:38}  {x['score']}")

print()
print("== CANDIDATE FILTERS ==")
for label, fn in [
    ("sum_gs < 2.5",            lambda x: x["sum_gs"] < 2.5),
    ("sum_gs < 2.7",            lambda x: x["sum_gs"] < 2.7),
    ("sum_gs < 3.0",            lambda x: x["sum_gs"] < 3.0),
    ("odds >= 1.25",            lambda x: x["odds"] and x["odds"] >= 1.25),
    ("odds >= 1.30",            lambda x: x["odds"] and x["odds"] >= 1.30),
    ("sum_gs<3.0 & odds>=1.25", lambda x: x["sum_gs"] < 3.0 and x["odds"] and x["odds"] >= 1.25),
]:
    fired = [x for x in settled if fn(x)]
    won = sum(1 for x in fired if x["result"] == "won")
    lost = sum(1 for x in fired if x["result"] == "lost")
    not_fired = [x for x in settled if not fn(x)]
    nf_won = sum(1 for x in not_fired if x["result"] == "won")
    nf_lost = sum(1 for x in not_fired if x["result"] == "lost")
    print(f"  {label:30}  blocked: {len(fired):2d}(W={won} L={lost})  kept: {len(not_fired):2d}(W={nf_won} L={nf_lost}) -> hit_rate {nf_won/max(1,nf_won+nf_lost)*100:.1f}%")
