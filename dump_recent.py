import json
import glob
import os

for path in sorted(glob.glob("history/*.json"))[-7:]:
    d = json.load(open(path))
    sr = d.get("slip_result", "?")
    name = os.path.basename(path)
    print()
    odds = d.get("total_odds", 0)
    print(f"{name} -> {sr}  odds={odds:.2f}")
    for leg in d.get("legs", []):
        r = leg.get("result", "?")
        c = leg.get("consensus", "?")
        lg = (leg.get("league") or "")[:22]
        fx = (leg.get("fixture") or "")[:42]
        sc = leg.get("score", "-")
        marker = "X" if r == "lost" else " "
        print(f" {marker} [{r:8}] c={c} {lg:22} {fx:42} {sc}")
