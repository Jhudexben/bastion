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
# TM=1 (default) plays with the new, not yet proven time management; TM=0 uses the old one.
if [ "${TM:-1}" = "1" ]; then EXTRA="-DTM_NEW"; else EXTRA=""; fi
make -j"$(nproc)" EXTRA="$EXTRA" || { echo "BUILD FAILED"; exit 1; }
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
            pkill -INT -f lichess-bot.py; sleep 240; pkill -KILL -f lichess-bot.py
            break
        fi
    done
) &
WATCHER=$!

cd "$BOT"
# Lichess sometimes refuses a connection made straight after another one ended. If the bot
# stops within three minutes, wait and try again, up to six times.
for TRY in 1 2 3 4 5 6; do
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
rm -f /tmp/lichess-config.yml /tmp/account.json
