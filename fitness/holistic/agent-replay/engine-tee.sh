#!/bin/bash
# Logs every stdin line the Strata server sends its engine (GEN <n> <keys> <ids>) for quality.py, then runs the engine.
mkdir -p "$HOME/.cache/factory/agent-replay/quality"
tee -a "$HOME/.cache/factory/agent-replay/quality/captured-stdin.txt" | \
  /home/erik/Documents/gits/Strata-latest/terminal/engine/strata "$@"
