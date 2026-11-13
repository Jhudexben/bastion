"""Turns the baseline match files into one table with implied ratings."""
import math, os, re, sys

out = sys.argv[1]
# Anchor ratings. The first two are Stockfish 11's own strength-limit scale.
# The last two are CCRL 40/15 single-CPU ratings read in November 2026.
anchors = [("sf11_at_2700", "Stockfish 11 limited to 2700", 2700, "SF11 scale"),
           ("sf11_at_2850", "Stockfish 11 limited to 2850", 2850, "SF11 scale"),
           ("sf8_full", "Stockfish 8, full strength", 3359, "CCRL 40/15"),
           ("sf11_full", "Stockfish 11, full strength", 3494, "CCRL 40/15")]
print("| Opponent | Result | Score | Implied rating | Scale |")
print("|---|---|---|---|---|")
for key, label, rating, scale in anchors:
    path = os.path.join(out, f"match_{key}.txt")
    text = open(path).read() if os.path.exists(path) else ""
    m = re.search(r"\+(\d+) =(\d+) -(\d+)\s+score ([\d.]+)% over (\d+) games", text)
    if not m:
        print(f"| {label} | not played | | | {scale} |")
        continue
    w, d, l, pct, n = int(m[1]), int(m[2]), int(m[3]), float(m[4]) / 100, int(m[5])
    if 0 < pct < 1:
        implied = f"{rating - 400 * math.log10(1 / pct - 1):.0f}"
    else:
        implied = "outside range"
    print(f"| {label} | +{w} ={d} -{l} of {n} | {pct:.1%} | {implied} | {scale} |")
print()
print("Implied ratings from scores under 10% or over 90% are unreliable.")
