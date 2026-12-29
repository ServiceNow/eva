<h1 align="center">A New End-to-end Framework for <br />Evaluating Voice Agents (EVA)</h1>

> *Most voice agent benchmarks evaluate either what the agent **does** or how it **sounds** — EVA evaluates both.*

[![Arxiv](https://img.shields.io/badge/arXiv-2605.13841-b31b1b?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2605.13841)
[![Website](https://img.shields.io/badge/Website-EVA-green?style=flat-square&logo=googlechrome)](https://servicenow.github.io/eva/)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-Rankings-orange?style=flat-square&logo=trophy)](https://servicenow.github.io/eva/#results)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/datasets/ServiceNow-AI/eva-bench)
[![Demo](https://img.shields.io/badge/Demo-See%20It-purple?style=flat-square&logo=rocket)](https://servicenow.github.io/eva/#demo)

**EVA** is an open-source evaluation framework for conversational voice agents that scores complete, multi-turn spoken conversations across two fundamental dimensions:

- 🎯 **EVA-A (Accuracy)** — Did the agent complete the task correctly and faithfully?
- ✨ **EVA-X (Experience)** — Was the interaction natural, concise, and appropriate for spoken dialogue?

Using a realistic **bot-to-bot architecture**, EVA runs fully automated evaluations without human listeners — end to end, from speech in to judgment out.

### 📊 What's included
- **Metrics** for both EVA-A and EVA-X, fully documented and validated with judge prompts, code, etc.
- **213 enteprise scenarios** across 3 domains targeting voice-specific failure modes
- **Results** for 12 cascade and audio-native systems (speech-to-speech models, large audio language models) — see [Experiment Setup](docs/experiment_setup.md) for model configurations.
- **Perturbation suite** that can apply a wide range of background noises, user accents, simulated connection degradation, and combined perturbations to test voice agents on realistic audio conditions. Accent variants require the ElevenLabs Agents caller.


<details>
<summary><h2>Quick Start</h2></summary>

### Cloning the Repository

> [!TIP]
> The judge validation datasets (`docs/metrics/judge_validation_datasets/*.jsonl`) are stored with [Git LFS](https://git-lfs.com/). They are not required to run EVA. If you want them, install Git LFS (e.g. `brew install git-lfs` or `sudo apt install git-lfs`), then run `git lfs install` before cloning. If you have already cloned the repo without Git LFS, also run `git lfs pull` inside the repo.

If you're only interested in running the latest stable version of EVA, you can clone with `--branch latest`, and optionally speed things up with `--depth 1 --no-tags --single-branch`.
```bash
git clone https://github.com/ServiceNow/eva.git --branch latest --depth 1 --no-tags --single-branch
```

Otherwise, for development, you can clone the default branch, `main`.
```bash
git clone https://github.com/ServiceNow/eva.git
```

### Installation

We recommend using [uv](https://docs.astral.sh/uv/) for fast, reliable dependency management. If you don't have `uv` installed, see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

This project requires **Python 3.11–3.13** (set via `requires-python` in `pyproject.toml`). `uv` will automatically select a compatible version. If you're using pip, make sure you're running a supported Python version.

```bash
cd eva

# Install all dependencies (uv automatically creates a virtual environment)
uv sync --all-extras

# Copy environment template
cp .env.example .env
# Edit .env with the API keys required by your selected providers
```

After installation, you can run EVA using either:
- `eva` — CLI entry point (e.g., `eva --help`)
- `python main.py` — script at the repo root (e.g., `python main.py --help`)

If using an IDE, point your Python interpreter to `.venv/bin/python` so commands run in the virtual environment automatically. Otherwise, prefix commands with `uv run` or activate the environment with `source .venv/bin/activate`.

<details>
<summary>Alternative: using pip</summary>

This project requires Python 3.11. If you need to manage multiple Python versions, consider using [pyenv](https://github.com/pyenv/pyenv).

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -e ".[dev]"
```

</details>

### Environment Variables

**Required:**
- `OPENAI_API_KEY` (or another LLM provider): Powers the assistant LLM and text judge metrics
- `EVA_MODEL_LIST`: Model deployments that reference your API key (see `.env.example`). Also configurable via `--model-list` CLI flag. Only used for regular LLMs.
- User simulation: `ELEVENLABS_API_KEY` (streaming STT) and `CARTESIA_API_KEY` (TTS) for the default cascade caller, plus a caller LLM deployment in `EVA_MODEL_LIST`. Its interruptions (on by default) also need `GEMINI_API_KEY` or `GOOGLE_API_KEY` (decisions) and `OPENAI_API_KEY` (barge-in replies)
- STT/TTS API key and model: Passed via `EVA_MODEL__STT_PARAMS` / `EVA_MODEL__TTS_PARAMS` (default provider is Cartesia)

**For all metrics:**
- `OPENAI_API_KEY`: GPT-5.2 for text judge metrics (faithfulness, task completion, conciseness, turn taking, etc.)
- `GOOGLE_APPLICATION_CREDENTIALS`: Gemini via Vertex AI (audio judge metrics)

**Key Environment Variables:**
```bash
# Framework Configuration
EVA_DOMAIN=airline
EVA_MAX_CONCURRENT_CONVERSATIONS=5
EVA_DEBUG=false                       # Run only 1 record for testing when enabled
EVA_RECORD_IDS=1.2.1,1.2.2            # Run specific records only (remove to run all records)

# User Simulator Configuration
EVA_USER_SIMULATOR__PROVIDER=cascade         # cascade | openai_realtime | elevenlabs
EVA_USER_SIMULATOR__MODEL=gpt-6.1-sol        # Caller LLM deployment name (must match EVA_MODEL_LIST)
EVA_USER_SIMULATOR__STT_MODEL=scribe_v2_realtime  # Streaming STT (ElevenLabs Scribe); needs ELEVENLABS_API_KEY
EVA_USER_SIMULATOR__TTS_MODEL=sonic-3.6      # Cartesia TTS; needs CARTESIA_API_KEY
EVA_USER_SIMULATOR__FEMALE_VOICE=f786b574-daa5-4673-aa0c-cbe3e8534c02  # Cartesia voice ID
EVA_USER_SIMULATOR__MALE_VOICE=a0e99841-438c-4a64-b679-ae501e7d6091    # Cartesia voice ID

# Pipeline Model Configuration (nested under EVA_MODEL__)
EVA_MODEL__LLM=gpt-5-mini             # LLM model name (must match EVA_MODEL_LIST)
EVA_MODEL__STT=deepgram               # deepgram | openai_whisper
EVA_MODEL__TTS=cartesia               # cartesia | elevenlabs

EVA_MODEL__STT_PARAMS={"api_key":"", "alias": "deepgram-nova-3", "model": "nova-3"}
EVA_MODEL__TTS_PARAMS={"api_key":"", "alias": "cartesia-sonic-3", "model": "sonic-3"}

# Or speech-to-speech model (mutually exclusive with LLM)
# EVA_MODEL__S2S=gpt-realtime-mini    # Audio-native model name (S2S, S2T+TTS)

# Logging
EVA_LOG_LEVEL=INFO                    # DEBUG | INFO | WARNING | ERROR
```

See `.env.example` for the complete list of configuration options.

#### User simulator

The **cascade caller** is the default user simulator. It chains three independently configured stages: streaming STT hears the assistant, a text LLM decides what the caller says, and TTS speaks it. Because the caller LLM works in text, metrics have access to the *intended* text the user was trying to say rather than only a transcript of the audio.

- **Caller LLM** (`EVA_USER_SIMULATOR__MODEL`) is a deployment name resolved via `EVA_MODEL_LIST`, like the assistant's. Configure a separate deployment if the caller's parameters need to differ from the assistant under test or the judges.
- **STT** (`EVA_USER_SIMULATOR__STT_MODEL`) must be a streaming model (name ending in `_realtime`) so the caller can hear the assistant as it speaks and interrupt. Requires `ELEVENLABS_API_KEY`.
- **TTS** (`EVA_USER_SIMULATOR__TTS_MODEL`) and the female/male voice IDs use Cartesia. Requires `CARTESIA_API_KEY`.

The cascade caller supports behavior, background-noise, and connection-degradation perturbations, and writes `user_simulator_events.jsonl`.

**Interruptions and back-channels.** While the agent speaks, the caller can cut in. Interrupt decisions and barge-in replies work on the agent's audio directly, so a slower, more accurate STT can handle regular turns without slowing barge-ins down.

- **Decision**: every `INTERRUPTION_POLL_SECONDS`, a Gemini Decisions API model (`EVA_USER_SIMULATOR__INTERRUPTION_MODEL`) hears the line so far, along with the caller's goal and the conversation, and returns P(interrupt). The caller barges in when that is at least `INTERRUPTION_MIN_PROBABILITY` and the decision took under `INTERRUPTION_MAX_DECISION_MS`. Barge-ins are limited by `INTERRUPTION_FIRST_TURN`, `INTERRUPTION_MIN_SECONDS`, `INTERRUPTION_COOLDOWN_SECONDS` and `INTERRUPTION_MAX_PER_CALL`.
- **Reply**: a pre-rendered opener ("Oh, actually-") plays at once while an OpenAI Realtime model (`EVA_USER_SIMULATOR__BARGE_IN_MODEL`, text only) writes the rest. That model has been hearing the line since it began, and the caller's TTS voice speaks its reply. `INTERRUPTION_CACHING` (on by default) warms the reply's prompt cache on each turn where a barge-in could happen: replies are faster, at extra token cost. A barge-in that leaves more than `MAX_BARGE_IN_GAP_MS` of silence after the opener fails the call, which is then rerun.
- **Back-channels**: short sounds ("mhm") from `data/sound_bank` play over long agent lines, about once every `BACK_CHANNEL_MEAN_SECONDS`. They never become a turn or appear in the transcript.
- **Testing**: `FORCED_INTERRUPTION_EVERY_TURNS` forces a barge-in on every Nth agent turn to exercise the barge-in path, whatever the decision model says. Leave it unset for official runs.

All settings take the `EVA_USER_SIMULATOR__` prefix and are described in `.env.example`. `evaluation_summary.json` reports barge-in and back-channel statistics (counts, decision and reply latencies). Each record's `user_simulator_usage.json` holds the caller's billable usage (tokens, audio seconds, characters) per component, and the run summary totals them under `user_simulator_usage`.

Two alternative callers are available via `EVA_USER_SIMULATOR__PROVIDER`:

- `openai_realtime` (beta): a speech-to-speech caller. It has not been validated at scale; it only exposes a *transcript* of the user's audio (so transcription errors can be mistaken for behavioral failures by `UserBehavioralFidelity`), and assistant turns are transcribed by Whisper.
- `elevenlabs`: ElevenLabs Agents, which require per-persona agent IDs. It is the only caller that supports accent perturbations and non-English languages.

### Running EVA

#### Pre-flight model check

Before a run starts, EVA sends one cheap real request to each configured model (LLM / STT / TTS / audio-LLM) and aborts immediately if any is unreachable or has bad credentials. Pass `--no-preflight` or `EVA_PREFLIGHT=false` to bypass it, and `--preflight-timeout-seconds` or `EVA_PREFLIGHT_TIMEOUT_SECONDS` to tune the per-model timeout (default 20).

#### Smoke Test

After configuring the assistant pipeline and the cascade caller (`ELEVENLABS_API_KEY`, `CARTESIA_API_KEY`, and a caller LLM in `EVA_MODEL_LIST`) in `.env`, run one ITSM record:

```bash
EVA_USER_SIMULATOR__PROVIDER=cascade \
EVA_DOMAIN=itsm \
EVA_RECORD_IDS=15 \
EVA_MAX_CONCURRENT_CONVERSATIONS=1 \
eva
```

#### Running with CLI Arguments

The CLI arguments take precedence over environment variables, which in turn take precedence over the `.env` file.

```bash
eva --domain airline --model.llm gpt-5-mini --max-concurrent-conversations 10
```

#### Running Multiple Configurations

Here is an example of shell loop to sweep over domains, models, or any combination of parameters.
Each iteration is an independent `eva` run. The loop continues on failure and exits with the last non-zero exit code.

```bash
exit_code=0;
for domain in airline itsm medical_hr; do
    for llm in gpt-5-mini gpt-5; do
        eva --domain "$domain" --model.llm "$llm" || exit_code=$?;
    done;
done;
exit $exit_code
```

:bulb: If you need a single command, like in Docker, you can wrap the shell script with `sh -c '...'`.

#### Running Specific Metrics

Re-run specific metrics on an existing run.

```bash
eva \
    --run-id <existing_run_id> \
    --metrics task_completion,faithfulness,conciseness
```

### Configuring EVA

EVA includes a Streamlit config editor for building your `.env` file interactively:

```bash
streamlit run apps/config_editor.py
```

The editor covers all variables grouped by tab (API keys, voice pipeline, model deployments, runtime settings, perturbations, etc.), with proper widgets for each type. See [`apps/README.md`](apps/README.md) for details.

### Adding a Language

**1. Run `add_culture_data.py`** — handles all one-time setup: generates culturally appropriate names and translated utterances for every dataset record, translates the assistant's opening greeting into `configs/agents/initial_messages.yaml`, generates a WER normalizer config, and patches `.env.example` with the new agent ID stubs.

```bash
PYTHONPATH=src python scripts/add_culture_data.py \
    --language it \
    --language-name Italian \
    --native-name italiano \
    --auto-generate-names
```

Re-running is safe — existing entries are skipped (idempotent). Use `--dry-run` to preview changes before writing.

For languages with significant regional spelling divergence (e.g. Portuguese, where pt-BR and pt-PT differ orthographically), pass `--include-spelling-variation` to also generate a spelling normalization map used during WER evaluation:

```bash
PYTHONPATH=src python scripts/add_culture_data.py \
    --language pt \
    --language-name Portuguese \
    --auto-generate-names \
    --include-spelling-variation
```

See the script's `--help` for the full argument reference.

**2. (Only if using the `elevenlabs` caller) Add your ElevenLabs agent IDs** — non-English languages currently require `EVA_USER_SIMULATOR__PROVIDER=elevenlabs`; skip this step with the default cascade caller. The script adds the variable stubs to `.env.example`; fill in the values in your `.env` (or use the config editor's **User Config** tab):

```bash
EVA_IT_USER_F=your_elevenlabs_agent_id_female
EVA_IT_USER_M=your_elevenlabs_agent_id_male
```

**3. Set `EVA_LANGUAGE` and run**:

```bash
EVA_LANGUAGE=it EVA_DOMAIN=airline python main.py
```

#### WER normalization for new languages

There are some automatically generated rules for WER calculation which will be generated with the `add_culture_data.py` script. To see the full implications of this auto generation, see [metrics/stt_wer.md](docs/metrics/stt_wer.md).

### Exploring Results

EVA includes a Streamlit analysis app for visualizing and comparing results:

```bash
streamlit run apps/analysis.py
```

The app reads from the `output/` directory by default and provides three views: cross-run comparison, run overview, and per-record detail (transcripts, audio, metrics, conversation traces). See [`apps/README.md`](apps/README.md) for full documentation.

### Using Docker

```bash
# Build the image
docker compose build

# Run a benchmark
docker compose run --rm benchmark
```

### Development Setup

Install pre-commit hooks to lint and format code, and Git LFS hooks so large data files are uploaded on push:

```bash
pre-commit install
git lfs install
```

Files matching the patterns in [`.gitattributes`](.gitattributes) are tracked by Git LFS automatically. To track a new kind of file, run `git lfs track "<pattern>"` and commit the updated `.gitattributes`.

If you make changes to the website or the judge prompts, the `build-website` pre-commit hook needs Node.js to rebuild the site. See the [`website/README.md`](website/README.md).

### Running Tests

Install the `[dev]` extra dependencies as shown in the [Installation](#installation) section.

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_postprocessor_transcript.py -v

# Run with coverage
pytest tests/ --cov=eva

# Run metrics tests
pytest tests/integration/test_metrics.py -v
```


</details>

## Evaluation Gap

Existing benchmarks evaluate voice agent components in isolation — speech understanding, TTS quality, or conversational dynamics — but none assess the full pipeline end to end. In real deployed systems, errors compound across modules and failure modes interact in ways that component-level evaluation cannot capture. EVA addresses this by treating voice agent quality as an integrated whole, evaluating accuracy and experience jointly across complete multi-turn spoken conversations.

| **Framework** | **Interaction Mode** | **Multi-turn** | **Tool Calling** | **Goal Completion** | **Experience Metrics** | **Pass@k<br>Pass^k** | **Supported Systems** |
|---|---|---|---|---|---|--------------------|---|
| **EVA** | Live bot-to-bot | ✅ | ✅ | ✅ <br>Task Completion, Speech Fidelity, Faithfulness | ✅ <br>Conciseness, Turn-taking, Latency, Progression | ✅                  | Audio-native, Cascade |
| **VoiceAgent&shy;Bench** | Static, TTS-synthesized | ✅ | ✅ | ⚠️ | ❌ | ❌                  | Audio-native, Cascade |
| **CAVA** | Partial simulation | ✅ | ✅ | ⚠️ | ⚠️ <br>Latency, Tone-awareness | ❌                  | Audio-native, Cascade |
| **FDB-v2** | Live, automated examiner | ✅ | ❌ | ❌ | ✅ <br>Turn-taking fluency, Correction handling, Safety | ❌                  | Audio-native |
| **FDB-v1** | Static, pre-recorded | ❌ | ❌ | ❌ | ✅ <br>Turn-taking, Backchanneling, Interruption | ❌                  | Audio-native |
| **FD-Bench** | Live, simulated | ❌ | ❌ | ❌ | ✅ <br>Interruption, Delay, Robustness | ❌                  | Audio-native |
| **Talking Turns** | Static, curated | ❌ | ❌ | ❌ | ✅ <br>Turn change, Backchannel, Interruption | ❌                  | Audio-native, Cascade |

## 🏗️ Architecture

EVA evaluates agents using a **bot-to-bot audio architecture** — no human listeners, no text replays. Two conversational AIs speak to each other over a live WebSocket connection, producing realistic speech-to-speech interactions that capture real STT behavior and turn-taking dynamics.

| Component                           | Role                                                                                                                                                                                                                                                                                         |
|-------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 🎭 **User Simulator** (cascade STT→LLM→TTS) | Plays the role of a caller with a defined goal and persona                                                                                                                                                                                                                   |
| 🤖 **Voice Agent** (Pipecat)        | The system under evaluation — supports cascade (STT→LLM→TTS) and speech-to-speech models                                                                                                                                                                                                     |
| 🔧 **Tool Executor**                | The engine that provides deterministic, reproducible tool responses via custom Python functions. It dynamically queries and modifies a predefined per-scenario database.                                                                                                                     |
| ✅ **Validators**                    | Automated checks that verify conversations are complete and that the user simulator faithfully reproduced its intended goal — no human annotation required. Conversations that fail validation are automatically regenerated, ensuring only clean, correctly executed runs enter evaluation. |
| 📊 **Metrics Engine**               | Scores each conversation using the audio recording, transcripts, and tool call logs.                                                                                                                                                                                                         |


## Output Structure

```
output/<run_id>/
├── config.json              # Run configuration snapshot
├── results.csv              # Quick results table
├── evaluation_summary.json  # Run statistics, incl. caller barge-ins and usage
├── metrics_summary.json     # Aggregate metrics (after metrics run)
├── metrics_summary.csv      # Per-category metrics breakdown
└── records/<record_id>/
    ├── result.json          # Conversation result
    ├── audio_assistant.wav  # Assistant audio channel
    ├── audio_user.wav       # User audio channel
    ├── audio_mixed.wav      # Mixed stereo audio
    ├── transcript.jsonl     # Turn-by-turn transcript
    ├── audit_log.json       # Complete interaction log
    ├── pipecat_logs.jsonl   # Pipecat framework events
    ├── user_simulator_events.jsonl # Provider-neutral caller events
    ├── user_simulator_usage.json   # Cascade caller billable usage
    └── metrics.json         # Per-record metric scores and details
```

## Metrics

| **🎯 EVA-A · Accuracy** | **✨ EVA-X · Experience** |
|---|---|
| *Did the agent complete the task correctly?* | *Was the conversational experience high quality?* |
|  **Task Completion** · Deterministic |  **Turn Taking** · Deterministic |
|  **Agent Speech Fidelity** · Audio LLM Judge `BETA` |  **Conciseness** · LLM Judge |
|  **Faithfulness** · LLM Judge |  **Conversation Progression** · LLM Judge |

See the [Metrics documentation](docs/metrics/README.md) for detailed scoring rubrics and judge prompts. For the data structures that metrics operate on, see [MetricContext documentation](docs/metric_context.md).

## 🗂️ Dataset

We created three datasets on different enterprise domains, each selected to target a distinct axis of difficulty for voice agents. All three require accurate transcription of structured named entities over voice (e.g., confirmation codes and employee identifiers), but differ in their primary challenge. **Airline Customer Service Management (CSM)** tests temporal reasoning and complex policy adherence in high-stakes flight rebooking scenarios. **Healthcare Human Resources Service Delivery (HRSD)** stresses entity density, requiring callers to communicate multiple registration and license numbers across clinical and administrative HR workflows. **Enterprise Information Technology Service Management (ITSM)** introduces branching conversational flows (e.g., incident resolution attempts must fail before ticket escalation is permitted) and tiered authentication reflecting the access sensitivity of different workflows.

Within each domain, scenarios span three dimensions: **Single-Intent** (one workflow per call), **Multi-Intent** (one to four concurrent workflows, testing compositional task completion without context loss), and **Adversarial** (hard policy constraints under social pressure, e.g., refusing compensation to an ineligible caller).

See the [Data documentation](docs/data.md) for a detailed breakdown of the data structure and scenario design, and the [Database & Tool Schema](docs/airline_database_tool_schema.md) for the airline scenario database format.


## Project Structure

```
eva/
├── main.py                    # Main entry point
├── pyproject.toml             # Python project configuration
├── apps/                      # Streamlit apps
├── Dockerfile                 # Docker configuration
├── compose.yaml               # Docker Compose configuration
├── src/eva/
│   ├── cli.py                 # CLI interface
│   ├── run_benchmark.py       # Benchmark runner
│   ├── models/                # Pydantic data models
│   ├── orchestrator/          # Framework execution
│   │   ├── runner.py          # Main orchestrator
│   │   ├── worker.py          # Per-conversation worker
│   │   ├── validation_runner.py # Validation runner
│   │   └── port_pool.py       # Port management
│   ├── assistant/             # Pipecat-based assistant
│   │   ├── agentic/           # Agent orchestration
│   │   ├── tools/             # Python-based tool implementations
│   │   ├── pipeline/          # Audio/LLM processing pipeline
│   │   └── services/          # STT/TTS/LLM factories
│   ├── user_simulator/        # Pluggable cascade (default), OpenAI Realtime, and ElevenLabs callers
│   ├── metrics/               # Evaluation metrics
│   │   ├── base.py            # Base metric classes
│   │   ├── processor.py       # Metrics context processor
│   │   ├── runner.py          # Metrics execution
│   │   ├── registry.py        # Metric registry
│   │   ├── aggregation.py     # Metric aggregation
│   │   ├── accuracy/          # Task completion metrics
│   │   ├── experience/        # Responsiveness, progression, turn-taking
│   │   ├── diagnostic/        # Diagnostic metrics (not in final scores)
│   │   └── validation/        # Quality control metrics
│   └── utils/                 # Utilities (LLM client, log processing)
├── scripts/                   # Utility scripts
│   ├── run_text_only.py       # Text-only evaluation runner
│   ├── docker_entrypoint.py   # Docker entry point
│   ├── check_version_bump.py  # Version checking
├── configs/                   # Configuration files
│   ├── prompts/               # Judge and simulation prompts
│   │   ├── judge.yaml         # Judge metric prompts
│   │   └── simulation.yaml    # User simulator prompts
│   └── agents/                # Agent configurations
│       └── airline_agent.yaml
├── docs/                      # Documentation
│   ├── metrics/               # Per-metric documentation
│   ├── data.md                # Data documentation
│   ├── experiment_setup.md    # Experiment setup guide
│   ├── llm_configuration.md   # LLM provider setup guide
│   ├── metric_context.md      # Metric context documentation
│   ├── limitations.md         # Known limitations
│   └── demo/                  # Demo audio files
├── data/                      # Data files
│   ├── airline_dataset.json   # Evaluation dataset
│   └── airline_scenarios/     # Per-record scenario databases
├── tests/                     # Test suite
│   ├── unit/                  # Unit tests
│   ├── integration/           # Integration tests
│   ├── artifacts/             # Test artifacts and fixtures
│   └── fixtures/              # Shared test fixtures
└── website/                   # Project website (React/TypeScript)
```

## Contributing

We welcome contributions! Please read our [Contributing Guidelines](CONTRIBUTING.md) before submitting a pull request. For larger features, we recommend reaching out first to ensure alignment with our roadmap.
