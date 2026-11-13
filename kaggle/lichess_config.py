"""Builds the lichess-bot config for Bastion from the project's default file."""
import os, sys, yaml

src, dst = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(src))

cfg["token"] = os.environ["LICHESS_TOKEN"]
cfg["pgn_directory"] = os.environ["PGN_DIR"]
cfg["pgn_file_grouping"] = "all"

e = cfg["engine"]
e["dir"] = os.environ["ENGINE_DIR"]
e["name"] = "bastion"
e["working_dir"] = os.environ["ENGINE_DIR"]
e["protocol"] = "uci"
e["ponder"] = False                    # Bastion does not ponder yet
e["uci_options"] = {"Hash": 256}       # only options Bastion understands
e["polyglot"]["enabled"] = False       # no opening book: the rating is the engine's own
for k in ("chessdb_book", "lichess_cloud_analysis", "lichess_opening_explorer", "online_egtb"):
    e["online_moves"][k]["enabled"] = False
e["draw_or_resign"]["resign_enabled"] = False
e["draw_or_resign"]["offer_draw_enabled"] = False

c = cfg["challenge"]
c["concurrency"] = 2                   # two games at once on four cores
c["accept_bot"] = True
c["variants"] = ["standard"]
c["time_controls"] = ["blitz", "rapid"]
c["min_increment"] = 1                 # network delay from Kaggle makes no-increment games unsafe
c["modes"] = ["casual", "rated"]

m = cfg["matchmaking"]
m["allow_matchmaking"] = True          # challenge other bots when idle
m["challenge_variant"] = "standard"
m["challenge_timeout"] = 1
m["challenge_initial_time"] = [180, 300]
m["challenge_increment"] = [2, 3]
m["challenge_mode"] = "rated"
m["opponent_rating_difference"] = 300

yaml.safe_dump(cfg, open(dst, "w"))
os.chmod(dst, 0o600)
print("config written (token not shown)")
