#!/usr/bin/env bash
# Runs Bastion as a Lichess bot for one Kaggle session.
# Needs LICHESS_TOKEN in the environment (a Lichess API token with the bot:play scope).
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HOURS=${HOURS:-11}
BOT=/tmp/lichess-bot
: "${LICHESS_TOKEN:?LICHESS_TOKEN is not set (add it to Kaggle Secrets and to the cell)}"

cd "$ROOT"
if [ "${THREATS:-0}" = "1" ]; then
    python3 tools/threat_apply.py threats || { echo "PATCH FAILED"; exit 1; }
fi
MAKE_NET=""
if [ -n "${RUN:-}" ] && [ -n "${NET:-}" ]; then
    rm -rf /tmp/res && git clone -q --depth 1 --branch results "$(git remote get-url origin)" /tmp/res || { echo "cannot read results branch"; exit 1; }
    [ -f "/tmp/res/$RUN/nets/$NET.nnue" ] || { echo "network not found: $RUN/nets/$NET.nnue"; exit 1; }
    MAKE_NET="NET=/tmp/res/$RUN/nets/$NET.nnue"
    echo "loaded custom network: $RUN/nets/$NET.nnue"
fi
# TM=1 (default) plays with the new, not yet proven time management; TM=0 uses the old one.
if [ "${TM:-1}" = "1" ]; then EXTRA="-DTM_NEW"; else EXTRA=""; fi
make -j"$(nproc)" EXTRA="$EXTRA" $MAKE_NET || { echo "BUILD FAILED"; exit 1; }

echo "time management: $([ -n "$EXTRA" ] && echo new || echo old)"
./bastion bench | tail -2

rm -rf "$BOT"
git clone -q --depth 1 https://github.com/lichess-bot-devs/lichess-bot "$BOT" || { echo "could not fetch lichess-bot"; exit 1; }
python3 -m pip -q install -r "$BOT/requirements.txt" 2>&1 | tail -1
[ "${COLOR_FIX:-1}" = "1" ] && python3 kaggle/lichess_color_patch.py "$BOT"

# A new account must be switched to a bot account once. Harmless if already done.
echo "account upgrade: $(curl -s -X POST -H "Authorization: Bearer $LICHESS_TOKEN" https://lichess.org/api/bot/account/upgrade)"

mkdir -p "$OUT/pgn"
ENGINE_DIR="$ROOT" PGN_DIR="$OUT/pgn" python3 kaggle/lichess_config.py "$BOT/config.yml.default" /tmp/lichess-config.yml || exit 1
# QUIET_HOURS: for that long the bot sends no challenges (it still accepts them). This lets a
# Lichess rate limit on challenges clear. Afterwards it reconnects with matchmaking on.
QUIET_HOURS=${QUIET_HOURS:-0}
if [ "$QUIET_HOURS" != "0" ]; then
    MATCH=0 ENGINE_DIR="$ROOT" PGN_DIR="$OUT/pgn" python3 kaggle/lichess_config.py "$BOT/config.yml.default" /tmp/lichess-quiet.yml || exit 1
fi

# Withdraw any challenge an earlier run left waiting.
python3 - <<'PY'
import json, os, urllib.request
tok = os.environ["LICHESS_TOKEN"]
def call(url, method="GET"):
    req = urllib.request.Request(url, method=method, headers={"Authorization": "Bearer " + tok})
    return urllib.request.urlopen(req, timeout=20).read()
try:
    out = json.loads(call("https://lichess.org/api/challenge")).get("out", [])
    for c in out:
        call("https://lichess.org/api/challenge/%s/cancel" % c["id"], "POST")
    print("leftover outgoing challenges withdrawn:", len(out))
except Exception as e:
    print("could not check leftover challenges:", type(e).__name__)
PY

# Tournament mode. TOURNAMENT = arena id or link, SWISS = swiss id or link.
# Optional: TEAM (team id, for team battles and team-only events), TPASSWORD (entry code).
join_event() {
    local kind=$1 id=${2##*/}; id=${id%%\?*}; id=${id%%#*}
    local args=(-s -X POST -H "Authorization: Bearer $LICHESS_TOKEN")
    [ -n "${TEAM:-}" ] && args+=(-d "team=$TEAM")
    [ -n "${TPASSWORD:-}" ] && args+=(-d "password=$TPASSWORD")
    [ "$kind" = tournament ] && args+=(-d "pairMeAsap=true")
    echo "join $kind $id: $(curl "${args[@]}" "https://lichess.org/api/$kind/$id/join")"
}
if [ -n "${TOURNAMENT:-}" ] || [ -n "${SWISS:-}" ]; then
    (
        while true; do      # join now, and again every few minutes in case the bot was paused
            [ -n "${TOURNAMENT:-}" ] && join_event tournament "$TOURNAMENT"
            [ -n "${SWISS:-}" ] && join_event swiss "$SWISS"
            sleep 300
        done
    ) &
    JOINER=$!
fi

# Remote stop: when kaggle/control/lichess_generation changes in the repository, this bot
# finishes its games and exits, so a newer run can take over the account.
rm -f /tmp/bastion_stop
GEN0=$(cat kaggle/control/lichess_generation 2>/dev/null)
(
    N=0
    while sleep 180; do
        N=$((N + 1))
        # Every half hour, save the log so the bot's activity can be read while it runs.
        [ $((N % 10)) -eq 0 ] && bash "$ROOT/kaggle/push.sh" "$OUT" "Progress: lichess $STAMP" > /dev/null 2>&1
        git -C "$ROOT" fetch -q origin main 2>/dev/null || continue
        GEN=$(git -C "$ROOT" show origin/main:kaggle/control/lichess_generation 2>/dev/null)
        if [ -n "$GEN" ] && [ "$GEN" != "$GEN0" ]; then
            echo "a newer bot run was requested: stopping this one"
            touch /tmp/bastion_stop
            pkill -INT -f lichess-bot.py; sleep 240; pkill -KILL -f lichess-bot.py
            break
        fi
    done
) &
WATCHER=$!

cd "$BOT"
# Lichess sometimes refuses a connection made straight after another one ended. If the bot
# stops within three minutes, wait and try again, up to six times.
if [ "$QUIET_HOURS" != "0" ]; then
    echo "quiet phase: $QUIET_HOURS hours without sending challenges"
    timeout -s INT -k 10m "${QUIET_HOURS}h" python3 -u lichess-bot.py --config /tmp/lichess-quiet.yml 2>&1 | grep --line-buffered -v -i "bearer"
    HOURS=$(python3 -c "print(max(0.5, $HOURS - $QUIET_HOURS))")
    [ -f /tmp/bastion_stop ] || { echo "quiet phase over: matchmaking on for the remaining $HOURS hours"; sleep 90; }
fi
for TRY in 1 2 3 4 5 6; do
    [ -f /tmp/bastion_stop ] && break
    T0=$(date +%s)
    timeout -s INT -k 20m "${HOURS}h" python3 -u lichess-bot.py --config /tmp/lichess-config.yml 2>&1 | grep --line-buffered -v -i "bearer"
    [ $(( $(date +%s) - T0 )) -gt 180 ] && break
    echo "bot stopped after $(( $(date +%s) - T0 )) seconds (try $TRY); waiting two minutes before trying again"
    sleep 120
done
cd "$ROOT"
[ -n "${JOINER:-}" ] && kill "$JOINER" 2>/dev/null
kill "$WATCHER" 2>/dev/null

curl -s -H "Authorization: Bearer $LICHESS_TOKEN" https://lichess.org/api/account > /tmp/account.json
python3 kaggle/lichess_summary.py /tmp/account.json "$OUT/pgn" | tee "$OUT/summary.md"
rm -f /tmp/lichess-config.yml /tmp/lichess-quiet.yml /tmp/account.json
