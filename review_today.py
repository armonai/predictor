import json, glob, os, re
import grader

grader.grade_all()
perf = grader.performance_summary()

print("=== PERFORMANCE ===")
for k in ("u45","o15","1x","combined"):
    s = perf[k]
    won = s.get("won", 0)
    lost = s.get("lost", 0)
    pending = s.get("pending", 0)
    hit = s.get("hit_rate", 0)
    roi = s.get("roi", 0)
    profit = s.get("total_profit", 0)
    print(f"{k}: {won}W-{lost}L pending={pending} hit={hit:.1f}% ROI={roi:+.1f}% profit={profit:+.2f}")

print()
print("=== CALIBRATION ===")
if hasattr(grader, "calibration_report"):
    cal = grader.calibration_report()
    print(json.dumps(cal, indent=2))
else:
    print("(no calibration_report function in grader)")

print()
print("=== PER-TEAM (team_stats present) ===")
team_results = {}
goal_shy_legs = []
super_lig_legs = []
for path in sorted(glob.glob("history/*_o15.json")):
    d = json.load(open(path))
    for leg in d.get("legs", []):
        result = leg.get("result")
        if result not in ("won","lost"):
            continue
        ts = leg.get("team_stats")
        if ts:
            for side in ("home","away"):
                name = ts[side]["name"]
                team_results.setdefault(name, {"won":0,"lost":0})
                team_results[name][result] += 1
            h_gs = ts["home"]["gs_avg"]
            a_gs = ts["away"]["gs_avg"]
            if h_gs <= 1.1 or a_gs <= 1.1:
                goal_shy_legs.append({
                    "fixture": leg["fixture"],
                    "h_gs": h_gs, "a_gs": a_gs,
                    "result": result,
                    "score": leg.get("score","-"),
                    "league": leg.get("league"),
                    "date": d.get("date"),
                })
        if leg.get("league") == "Super Lig":
            super_lig_legs.append({
                "fixture": leg["fixture"],
                "result": result,
                "score": leg.get("score","-"),
                "date": d.get("date"),
            })

teams_2plus_losses = [(t, r) for t, r in team_results.items() if r["lost"] >= 2]
print(f"Teams with team_stats: {len(team_results)}")
print(f"Teams in 2+ losing O1.5 legs: {len(teams_2plus_losses)}")
for t, r in sorted(teams_2plus_losses, key=lambda x: -x[1]["lost"]):
    print(f"  {t}: {r['won']}W-{r['lost']}L")

print()
won = sum(1 for x in goal_shy_legs if x["result"] == "won")
lost = sum(1 for x in goal_shy_legs if x["result"] == "lost")
print(f"GOAL-SHY (home.gs<=1.1 OR away.gs<=1.1): N={len(goal_shy_legs)} W={won} L={lost}")
for x in goal_shy_legs:
    print(f"  {x['result']:6} {x['date']} {x['fixture'][:38]:38} h_gs={x['h_gs']} a_gs={x['a_gs']} ({x['score']}) {x['league']}")

print()
print(f"SUPER LIG O1.5: N={len(super_lig_legs)}")
for x in super_lig_legs:
    print(f"  {x['result']:6} {x['date']} {x['fixture'][:40]:40} ({x['score']})")

print()
print("=== O1.5 OVERALL FOR FILTER BACKTEST ===")
all_o15 = []
for path in sorted(glob.glob("history/*_o15.json")):
    d = json.load(open(path))
    for leg in d.get("legs", []):
        result = leg.get("result")
        if result not in ("won","lost"):
            continue
        all_o15.append(leg)
print(f"Total settled O1.5 legs: {len(all_o15)} ("
      f"W={sum(1 for x in all_o15 if x['result']=='won')} "
      f"L={sum(1 for x in all_o15 if x['result']=='lost')})")
