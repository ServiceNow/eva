"""Smoke-test the Meta voice API assistant server (framework=muse_realtime_voice) against the live API with typed caller turns.

Builds ``MuseRealtimeVoiceAssistantServer`` for one record (EVA's tools on the record's scenario DB) from the ``.env``
settings, opens a session, plays the greeting, sends each ``--turn`` as a typed caller message, then prints
what came back: event counts, backend delegation steps, tool calls, the audit-log conversation and the
session debug link. The assistant audio is written to ``<out>/audio_assistant.wav``. No user simulator is
involved, so this checks the API client (handshake, events, backend tool loop, audio), not turn-taking.

    uv run python scripts/muse_realtime_voice_smoke.py --domain airline --record-id 1.1.2 \\
        --turn "Hi, I need to change my flight. My confirmation number is ZK3FFW and my last name is Smith."
"""

import argparse
import asyncio
import json
import wave
from collections import Counter
from pathlib import Path

import websockets

from eva.assistant.muse_realtime_voice_server import MuseRealtimeVoiceAssistantServer, _MuseConnection
from eva.assistant.openai_realtime_server import OPENAI_SAMPLE_RATE
from eva.assistant.pipeline.observers import FrameworkLogWriter, MetricsLogWriter
from eva.models.agents import AgentConfig
from eva.models.config import RunConfig
from eva.models.record import EvaluationRecord
from eva.utils.culture import resolve_scenario_db


def build_server(config: RunConfig, record_id: str, out: Path) -> MuseRealtimeVoiceAssistantServer:
    """The assistant server for one record, as the worker builds it, with the record's resolved scenario DB."""
    record = next(r for r in EvaluationRecord.load_dataset(config.dataset_path) if r.id == record_id)
    db = json.loads((Path(config.tool_mocks_path) / f"{record.id}.json").read_text())
    resolved = resolve_scenario_db(
        db,
        record.culture_overrides,
        config.language,
        record.romanized_culture_overrides,
        aliases_dir=config.aliases_path,
    )
    out.mkdir(parents=True, exist_ok=True)
    db_path = out / "scenario_db.json"
    db_path.write_text(json.dumps(resolved, ensure_ascii=False, indent=2))
    server = MuseRealtimeVoiceAssistantServer(
        current_date_time=record.current_date_time,
        pipeline_config=config.model,
        agent=AgentConfig.from_yaml(config.agent_config_path),
        agent_config_path=str(config.agent_config_path),
        scenario_db_path=str(db_path),
        output_dir=out,
        port=0,
        conversation_id=record.id,
        language=config.language,
    )
    server._fw_log = FrameworkLogWriter(out)
    server._metrics_log = MetricsLogWriter(out)
    return server


async def run(args: argparse.Namespace) -> None:
    config = RunConfig(domain=args.domain)
    out = Path(args.out)
    server = build_server(config, args.record_id, out)
    server._session_id = f"evasmoke{args.record_id.replace('.', '')}{int(asyncio.get_running_loop().time())}"[:16]

    counts: Counter[str] = Counter()
    handle = server._handle_muse_event

    async def counting_handle(message, *rest):
        counts[message["type"]] += 1
        await handle(message, *rest)

    server._handle_muse_event = counting_handle
    url = server._session_url()

    async with websockets.connect(url, **server._connect_options(url)) as ws:
        conn = _MuseConnection(ws, on_send=lambda event: server._log_event("client", event))
        await server._send_handshake(ws)
        await server._wait_for_session_created(ws)
        print(f"session {server._session_id}")
        events = asyncio.create_task(server._process_muse_events(ws, conn, None, asyncio.Queue()))

        print(f"> greeting: {server.initial_message}")
        await server._send_greeting(conn)
        await asyncio.sleep(args.wait)
        for text in args.turn:
            print(f"> caller: {text}")
            await conn.send(
                {
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
                }
            )
            await conn.send({"type": "response.create"})
            await asyncio.sleep(args.wait)
        events.cancel()

    with wave.open(str(out / "audio_assistant.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(OPENAI_SAMPLE_RATE)
        wav.writeframes(bytes(server.assistant_audio_buffer))
    server.audit_log.save(out / "audit_log.json")

    print(f"\nevents: {dict(sorted(counts.items()))}")
    print(f"assistant audio: {len(server.assistant_audio_buffer) / (2 * OPENAI_SAMPLE_RATE):.1f} s")
    for line in (out / "framework_logs.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry.get("type") in ("delegation", "delegation_response_done", "tool_call"):
            print(f"  {entry['type']}: {json.dumps(entry.get('data', entry), ensure_ascii=False)[:300]}")
    print("conversation:")
    for message in server.audit_log.get_conversation_messages():
        print(f"  {json.dumps(message.model_dump(exclude_none=True), ensure_ascii=False)[:300]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", default="airline", choices=["airline", "itsm", "medical_hr"])
    parser.add_argument("--record-id", default="1.1.2")
    parser.add_argument("--turn", action="append", default=[], help="A typed caller turn; repeat for more.")
    parser.add_argument("--wait", type=float, default=30.0, help="Seconds to wait after each turn.")
    parser.add_argument("--out", default="output/muse_realtime_voice_smoke")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
