"""Makes lichess-bot ask for a colour when it challenges (it normally sends none).
Each challenge picks White or Black at random on our side. Usage: lichess_color_patch.py <lichess-bot dir>"""
import re, sys

path = sys.argv[1].rstrip("/") + "/lib/matchmaking.py"
src = open(path).read()
m = re.search(r'^([ \t]*)params(?::[^=\n]*)?=\s*\{"rated":[^\n]*\}\s*$', src, flags=re.M)
if not m or "BASTION_COLOR" in src:
    print("colour patch: NOT applied (source layout changed or already patched)")
    sys.exit(0)
indent = m.group(1)
add = (f'\n{indent}import random as _r  # BASTION_COLOR\n'
       f'{indent}params["color"] = _r.choice(["white", "black"])')
open(path, "w").write(src[:m.end()] + add + src[m.end():])
print("colour patch: applied (challenges now ask for a random colour)")
