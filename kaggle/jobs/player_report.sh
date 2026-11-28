#!/usr/bin/env bash
# Downloads a Lichess player's public profile and recent games (no token needed).
set -uo pipefail
OUT=$1
PLAYER=${PLAYER:-Jhudex}
MAX=${MAX:-600}
curl -s "https://lichess.org/api/user/$PLAYER" > "$OUT/profile.json"
curl -s "https://lichess.org/api/user/$PLAYER/rating-history" > "$OUT/rating_history.json"
curl -s -H "Accept: application/x-chess-pgn" ${LICHESS_TOKEN:+-H "Authorization: Bearer $LICHESS_TOKEN"} \
  "https://lichess.org/api/games/user/$PLAYER?max=$MAX&clocks=true&evals=true&opening=true&moves=true&tags=true" > "$OUT/games.pgn"
{
  echo "# Player report data: $PLAYER"
  echo "- profile bytes: $(wc -c < "$OUT/profile.json")"
  echo "- games downloaded: $(grep -c '^\[Event ' "$OUT/games.pgn")"
} | tee "$OUT/summary.md"
