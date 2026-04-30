#!/bin/bash
cd "$(dirname "$0")"
gcc -Wall -Wextra -std=c99 -o transport_replay_smoke transport_replay_smoke.c