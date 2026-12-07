# AgentWars — Python Starter (`AgentWars-py`)

Official Python starter repository for **IEEE BIT CIS AgentWars: Isolation Arena**.

> **Important:** **DO NOT modify `client/`**. All your bot logic belongs in `play.py` (or helper modules you import from `play.py`).

This fork connects the team's `IsolationMasterAgent` to the official Python SDK. The SDK client remains unchanged; the agent implementation is in `agentwars/` and the callback bridge is in `play.py`.

## Setup

Requires Python 3.10+ and `websockets>=12.0`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Available Commands

```bash
# Syntax / compile check
python -m compileall -q play.py client agentwars

# Run your agent (TEAM_TOKEN is required)
TEAM_TOKEN=<your-team-token> python3 play.py

# Run against a specific server URL
TEAM_TOKEN=<your-team-token> SERVER_URL=ws://<host>:8080/ws/agent python3 play.py

# Profile agent-only setup_match / on_turn / on_match_end CPU & memory cost
TEAM_TOKEN=<your-team-token> python3 -m client.profile --matches 5 --server ws://localhost:8080/ws/agent
```

For the AgentWars tournament server, copy `.env.example` to `.env`, set `TEAM_TOKEN` locally, and run `python play.py`. The `.env` file, learned memory, and match replay logs are excluded from Git. Replay records capture the agent's observed board, legal directions, chosen action, and search metrics for post-match review.

## Configuration (Environment Variables)

All settings can be configured via environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `TEAM_TOKEN` | *(required)* | Secret team slot token (`Slot A` or `Slot B`). Client exits with an error if missing. |
| `SERVER_URL` | `ws://localhost:8080/ws/agent` | AgentWars server WebSocket URL |
| `TEAM_NAME` | `MyPythonAgent` | Optional local display name |
| `VIEWER_PORT` | `3000` | Local viewer port (`3001, 3002...` fallback if in use; `0` disables) |

## Implementing Your Agent (`play.py`)

Edit `play.py` and implement:

- `setup_match(start, tournament_state)` — Called when a match starts (`start` has `match_id`, `you`, `pos`, `opp_start`, `obstacles`, `turn_timeout_ms`, `max_strikes`). Return a `match_state` object/dict.
- `on_turn(state, match_state, tournament_state)` — Called on each turn. Return `move(direction)` (`"N"`, `"NE"`, `"E"`, `"SE"`, `"S"`, `"SW"`, `"W"`, `"NW"`) or `place_bomb(countdown)` (`2..5` when `state.has_bomb` is `True`).
- `on_match_end(end, match_state, tournament_state)` — Called when a match finishes (`end.winner`, `end.reason`, `end.t`).

### Helpful Board Utilities (`client`)

`state` (a `TurnState`) includes `state.board` (`BoardState`) with:
- `state.board.legal_moves()` — List of legal directions from your current position
- `state.board.is_legal_move(direction)` — Check if a direction is legal
- `state.board.simulate_move(direction)` — Returns `(row, col)` if legal, else `None`
- `state.board.in_vision(row, col)` — Whether `[row, col]` is in the current 5x5 fog-of-war window
- `state.board.trails` / `state.board.obstacles` / `state.board.opp` — Remembered and visible board state

## Local Match Viewer

While `play.py` is running, open `http://127.0.0.1:3000` (or the port logged at startup) to inspect:
- 9x9 grid with bright 5x5 fog-of-war vision box and dimmed remembered trails/cells
- Turn scrubber, HUD (turn, strikes, bomb status, match result), and live event log
