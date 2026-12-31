# Conversation Valid End

> **Validation Metric**: Incomplete conversations produce unreliable metric results — this must pass before other metrics can be trusted.

## Overview

Deterministic validation metric that verifies the conversation reached a definitive end. This is a quality control metric: it separates conversations that finished from ones that timed out, errored or dropped, so the other metrics are only trusted on finished calls.

## How It Works

### Evaluation Method

- **Type**: Deterministic (log file inspection)
- **Granularity**: Conversation-level

### Input Data

Uses `output_dir` from MetricContext to read `user_simulator_events.jsonl`, plus the turn timestamps used to detect an agent timeout on the user's turn.

### Evaluation Methodology

1. If the agent timed out on the user's final turn, return 1.0 (a definitive terminal state).
2. Otherwise read the last line of `user_simulator_events.jsonl`.
3. Return 1.0 if it is a `connection_state` event whose `details.reason` is one of:
   - `goodbye`: the user simulator said goodbye and called `end_call`
   - `assistant_hangup`: the assistant server ended the call on purpose and said so with `signal_assistant_hangup()` (see the [assistant server contract](../assistant_server_contract.md#ending-the-call-from-the-assistant))
4. Return 0.0 for any other reason, including `assistant_disconnect` (`elevenlabs_disconnect` with the ElevenLabs user simulator): the assistant's WebSocket closed without that signal, which looks the same as a crash.

### Scoring

- **Scale**: Binary (0.0 or 1.0)
- **Normalization**: Already 0-1 scale
- Conversations scoring 0 may have timed out, errored, dropped, or had the user simulator fail to call `end_call`

## Example Output

```json
{
  "name": "conversation_valid_end",
  "score": 1.0,
  "normalized_score": 1.0,
  "details": {
    "ended_properly": true,
    "last_event_type": "connection_state",
    "reason": "goodbye",
    "details": "end_call was called successfully",
    "file_path": "<record_dir>/user_simulator_events.jsonl"
  }
}
```

## Related Metrics

- [user_behavioral_fidelity.md](user_behavioral_fidelity.md) - Validates user simulation quality

## Implementation Details

- **File**: `src/eva/metrics/validation/conversation_valid_end.py`
- **Class**: `ConversationValidEndMetric`
- **Base Class**: `CodeMetric`
- **Configuration**: None (deterministic validation)
