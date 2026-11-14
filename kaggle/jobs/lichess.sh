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

cd "$BOT"
timeout -s INT -k 20m "${HOURS}h" python3 -u lichess-bot.py --config /tmp/lichess-config.yml 2>&1 | grep --line-buffered -v -i "bearer"
cd "$ROOT"

curl -s -H "Authorization: Bearer $LICHESS_TOKEN" https://lichess.org/api/account > /tmp/account.json
python3 kaggle/lichess_summary.py /tmp/account.json "$OUT/pgn" | tee "$OUT/summary.md"
rm -f /tmp/lichess-config.yml /tmp/account.json
