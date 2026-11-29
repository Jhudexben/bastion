"""Builds the lichess-bot config for Bastion from the project's default file."""
import os, sys, yaml

src, dst = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(src))

cfg["token"] = os.environ["LICHESS_TOKEN"]
cfg["pgn_directory"] = os.environ["PGN_DIR"]
cfg["pgn_file_grouping"] = "all"
cfg["move_overhead"] = 700             # ms kept back per move for network delay (the default 2000 is too much for bullet)

e = cfg["engine"]
e["dir"] = os.environ["ENGINE_DIR"]
e["name"] = "bastion"
e["working_dir"] = os.environ["ENGINE_DIR"]
e["protocol"] = "uci"
e["ponder"] = os.environ.get("PONDER", "1") == "1"   # think on the opponent's time (Bastion 0.5+)
e["uci_options"] = {"Hash": 1024, "Threads": int(os.environ.get("THREADS", str(max(1, (os.cpu_count() or 4) // int(os.environ.get("GAMES", "2")))))), "Contempt": int(os.environ.get("CONTEMPT", "15")),
                    "RatingContempt": int(os.environ.get("RATING_CONTEMPT", "10")), "OwnRating": int(os.environ.get("OWN_RATING", "2800"))}   # 1 GB per game; threads split the cores between the games at once (more threads than cores loses strength); avoid draws while not worse
e["polyglot"]["enabled"] = False       # no opening book: the rating is the engine's own
om = e["online_moves"]
for k in ("chessdb_book", "lichess_cloud_analysis", "lichess_opening_explorer", "online_egtb"):
    om[k]["enabled"] = False
if os.environ.get("EGTB", "0") == "1":   # off by default: Bastion plays its own endgames
    # Endgames with seven or fewer pieces: play the proven best move from Lichess's tablebase.
    om["online_egtb"]["enabled"] = True
    om["online_egtb"]["source"] = "lichess"
    om["online_egtb"]["max_pieces"] = 7
    om["online_egtb"]["min_time"] = 10
    om["online_egtb"]["move_quality"] = "best"
if os.environ.get("BOOK", "1") == "1":
    # Opening moves from the public chessdb database: instant, and no clock spent on them.
    # These moves are not Bastion's own, so rating tests never use this.
    om["chessdb_book"]["enabled"] = True
    om["chessdb_book"]["move_quality"] = "good"     # picks among the sound moves, for variety
    om["chessdb_book"]["min_time"] = 10
    om["max_out_of_book_moves"] = 3                  # stop asking soon after the game leaves the book
    if "max_depth" in om:
        om["max_depth"] = int(os.environ.get("BOOK_MOVES", "8"))   # book for the first 8 moves only
print("opening book:", "chessdb (first moves only)" if om["chessdb_book"]["enabled"] else "off")
e["draw_or_resign"]["resign_enabled"] = True     # resign only when hopelessly lost,
e["draw_or_resign"]["resign_score"] = -1500      # about a queen and more down on Bastion's scale,
e["draw_or_resign"]["resign_moves"] = 6          # for six moves running
d = e["draw_or_resign"]
d["offer_draw_enabled"] = True         # offer (and accept) a draw in dead-level endgames,
d["offer_draw_score"] = 10             # i.e. within 0.10 of level
d["offer_draw_moves"] = 15             # for 15 moves running
d["offer_draw_pieces"] = 6             # with six or fewer pieces on the board

c = cfg["challenge"]
c["concurrency"] = int(os.environ.get("GAMES", "2"))   # two games at once: one physical processor each on Kaggle
c["accept_bot"] = True
VARIANTS = [v for v in os.environ.get("VARIANTS", "standard,chess960,kingOfTheHill,threeCheck").split(",") if v]
c["variants"] = VARIANTS            # only variants whose rules the engine implements
c["time_controls"] = ["bullet", "blitz", "rapid", "classical", "correspondence"]   # everything a bot may play
c["min_increment"] = 0                 # accept any clock, including no increment
c["max_increment"] = 180
c["min_base"] = 0
c["max_base"] = 10800
c["max_days"] = 14
c["modes"] = ["casual", "rated"]

m = cfg["matchmaking"]
m["allow_matchmaking"] = True          # challenge other bots when idle
m["challenge_variant"] = os.environ.get("SEEK_VARIANT", "standard")   # its own challenges are standard chess; variants are accepted when others ask
m["challenge_timeout"] = 2
m["allow_during_games"] = False        # Lichess rate-limits challenges: only seek a game when idle,
m["challenge_filter"] = "coarse"       # and do not keep asking bots that have declined
m["challenge_initial_time"] = [60, 120, 180, 300, 600]   # bullet, blitz and rapid
m["challenge_increment"] = [1, 2, 3, 5]
m["challenge_mode"] = "rated"
m["opponent_rating_difference"] = 300
m["rating_preference"] = "high"        # prefer the stronger opponents within that range

if os.environ.get("MATCH", "1") != "1":
    m["allow_matchmaking"] = False     # quiet phase: accept games, send no challenges
    print("matchmaking: off (accepting challenges only)")

if os.environ.get("TOURNAMENT") or os.environ.get("SWISS"):
    # Tournament mode: play only the games the tournament pairs, one at a time, at full strength.
    m["allow_matchmaking"] = False
    c["concurrency"] = 1
    c["max_base"] = 0                  # with both limits at zero every outside challenge is declined
    c["max_increment"] = 0
    c["min_increment"] = 0
    print("tournament mode: matchmaking off, outside challenges declined, one game at a time")

yaml.safe_dump(cfg, open(dst, "w"))
os.chmod(dst, 0o600)
print("config written (token not shown)")
