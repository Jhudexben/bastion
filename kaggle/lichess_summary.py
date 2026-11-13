"""Summary of a Lichess session: current ratings and this session's results."""
import glob, json, os, re, sys

acc = json.load(open(sys.argv[1]))
name = acc.get("username", "?")
print(f"# Lichess session: {name}\n")
print(f"Profile: https://lichess.org/@/{name}\n")
print("| Speed | Rating | Games | Provisional |")
print("|---|---|---|---|")
for speed in ("bullet", "blitz", "rapid", "classical"):
    p = acc.get("perfs", {}).get(speed)
    if p:
        print(f"| {speed} | {p.get('rating')} | {p.get('games')} | {'yes' if p.get('prov') else 'no'} |")

w = d = l = 0
for f in glob.glob(os.path.join(sys.argv[2], "*.pgn")):
    for g in open(f, errors="replace").read().split("\n\n[Event ")[0:]:
        white = re.search(r'\[White "([^"]*)"', g)
        res = re.search(r'\[Result "([^"]*)"', g)
        if not white or not res:
            continue
        r, we = res.group(1), white.group(1).lower() == name.lower()
        if r == "1/2-1/2": d += 1
        elif (r == "1-0") == we: w += 1
        elif r in ("1-0", "0-1"): l += 1
print(f"\nThis session: {w} wins, {d} draws, {l} losses ({w + d + l} games)")
