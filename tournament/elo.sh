#!/usr/bin/env bash
set -euo pipefail

ROUNDS=500
SF_DEPTH=8

usage() {
    echo "Usage: $0 --assist A --temperature T --elo E" >&2
    echo "Example: $0 --assist 1 --temperature 0 --elo 1600" >&2
    exit 1
}

ASSIST=""
TEMPERATURE=""
SF_ELO=""

while [ "$#" -gt 0 ]; do
    [ "$#" -ge 2 ] || usage
    case "$1" in
        --assist) ASSIST="$2" ;;
        --temperature) TEMPERATURE="$2" ;;
        --elo) SF_ELO="$2" ;;
        *) usage ;;
    esac
    shift 2
done

[ -n "$ASSIST" ] && [ -n "$TEMPERATURE" ] && [ -n "$SF_ELO" ] || usage

NUMBER='^[0-9]+([.][0-9]+)?$'
INTEGER='^[1-9][0-9]*$'
[[ "$TEMPERATURE" =~ $NUMBER ]] || { echo "Invalid number: $TEMPERATURE" >&2; exit 1; }
[[ "$SF_ELO" =~ $INTEGER ]] || { echo "Invalid integer: $SF_ELO" >&2; exit 1; }
[[ "$ASSIST" == 0 || "$ASSIST" == 1 ]] || { echo "assist must be 0 or 1" >&2; exit 1; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUTECHESS="$ROOT/CuteChess/CuteChess_1.3.0-beta4_Mac_Apple_Silicon/build/cutechess-cli"
STOCKFISH="$(command -v stockfish)"
OUT="$ROOT/tournament/out.tmp"
TAG="assist_${ASSIST}_temperature_${TEMPERATURE}_elo_${SF_ELO}_depth_${SF_DEPTH}"
SETUP="assist $ASSIST | temperature $TEMPERATURE | stockfish elo $SF_ELO | depth $SF_DEPTH"

echo "== $SETUP ($((2 * ROUNDS)) games)"

mkdir -p "$OUT"

"$ROOT/.venv/bin/python" - "$OUT/openings.tmp.pgn" "$ROUNDS" <<'PY'
import random
import sys

import chess
import chess.pgn

rng = random.Random(42)
with open(sys.argv[1], "w") as f:
    for _ in range(int(sys.argv[2])):
        board = chess.Board()
        for _ in range(8):
            board.push(rng.choice(list(board.legal_moves)))
        print(chess.pgn.Game.from_board(board), end="\n\n", file=f)
PY

"$CUTECHESS" \
    -engine name=plygpt "cmd=$ROOT/plygpt.py" "dir=$ROOT" tc=inf \
        "option.Assist=$ASSIST" "option.Temperature=$TEMPERATURE" \
    -engine name=stockfish "cmd=$STOCKFISH" tc=inf "depth=$SF_DEPTH" option.Threads=1 \
        option.UCI_LimitStrength=true "option.UCI_Elo=$SF_ELO" \
    -each proto=uci restart=off \
    -openings "file=$OUT/openings.tmp.pgn" format=pgn order=sequential \
    -games 2 -repeat -rounds "$ROUNDS" -concurrency 4 -maxmoves 150 -recover \
    -pgnout "$OUT/games_$TAG.tmp.pgn" | tee "$OUT/result_$TAG.tmp.log"

read -r DIFF ERR < <(awk '/^Elo difference/ {gsub(",", "", $5); print $3, $5}' "$OUT/result_$TAG.tmp.log" | tail -1)
SCORE="$(awk '/^Score of/ {s = $0} END {print s}' "$OUT/result_$TAG.tmp.log")"

echo
echo "$SCORE"
LEVEL="$(awk -v s="$SF_ELO" -v d="$DIFF" 'BEGIN {if (d ~ /^-?[0-9]+([.][0-9]+)?$/) printf "%d", s + d; else print "n/a"}')"
echo "== $SETUP: $DIFF +/- $ERR Elo -> about $LEVEL"
