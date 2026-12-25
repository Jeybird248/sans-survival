#!/usr/bin/env bash
# Download Bad Time Simulator (https://github.com/Jcw87/c2-sans-fight) at the two revisions this project uses.
set -euo pipefail
cd "$(dirname "$0")/.."
get() {  # folder, commit
    [ -d "third_party/$1/.git" ] || git -c init.defaultBranch=main init -q "third_party/$1"
    git -C "third_party/$1" fetch -q --depth 1 https://github.com/Jcw87/c2-sans-fight "$2"
    git -C "third_party/$1" -c core.autocrlf=false checkout -q --detach FETCH_HEAD
}
get c2-sans-fight 0bb6afe3764d3f4081ec00da1552950b2c2b08e4          # source: attack scripts
get c2-sans-fight-export a1732fcddc0487e47ec8d903bcb0049a627e69c7   # browser build
python3 -c "from sans_arena.real_game.session import verify_and_map; verify_and_map(); print('game files OK')"
