# Submitting Third-Party Results

Most systems on the [EVA-Bench leaderboard](https://servicenow.github.io/eva/#results) are evaluated by the EVA team. We also accept results from teams who run EVA-Bench on their own systems. These **third-party submissions** are listed with a **Third-Party Evaluated** badge. The badge means that an external organization ran the evaluation and submitted the results, and that we verified them but did not reproduce them independently.

This page explains what to run, what to send us, and how we verify a submission.

## 1. Run the benchmark

To be comparable with the other systems on the leaderboard, your run must use the same benchmark code, data and evaluation settings.

- **Code version.** Run from the [`main`](https://github.com/ServiceNow/eva/tree/main) branch, and tell us the commit you used. The metrics and simulation code version (`metrics_version` and `simulation_version` in `src/eva/__init__.py`) is recorded with each run, so we can check it against the leaderboard.
- **Allowed changes.** You may add code that connects EVA to your system, such as a new assistant server under `src/eva/assistant/` and its registration and config. Do not change these:
  - datasets, scenario databases and tool mocks (`data/`)
  - agent configs (`configs/agents/`) and prompts (`configs/prompts/`)
  - metrics, judges and aggregation (`src/eva/metrics/`)
  - the user simulator (`src/eva/user_simulator/`)
  - validation thresholds and rerun logic

  If your system cannot run without one of these changes, contact us before you run so we can decide whether the results can be listed.
- **Coverage.** Run all scenarios in all three domains (`airline`, `itsm`, `medical_hr`), with 3 trials per scenario for English (`--num-trials 3`) and 1 trial per scenario for other languages (`--num-trials 1`).
- **Caller and judges.** Keep the defaults for the user simulator (cascade caller) and for every judge model and judge parameter.
- **Validation and reruns.** Keep EVA's conversation validation and its automatic reruns of failed conversations. Report every conversation that remains invalid after the reruns. Do not drop or rerun scenarios by hand.
- **Language.** Say which language(s) you ran (`--language`). The English and multilingual leaderboards are listed separately.

## 2. What to send us

Share everything below as one archive or a shared folder link.

1. **System description.** The model or product name as it should appear on the leaderboard, its exact version or model ID, its architecture (speech-to-speech, hybrid or cascade, and the components it uses), and any non-default settings such as reasoning effort or voice.
2. **Code.** The git commit SHA you ran from, and a single patch (`git diff` or `git format-patch`) with all your changes against that commit. The patch must have the same code you ran. Leave out only secrets and internal endpoints.
3. **Run outputs.** The complete `output/<run_id>/` directory for each domain, as EVA wrote it:
   - `config.json`, with API keys redacted (keep its `provenance` block)
   - `results.csv`, `metrics_summary.json` and `evaluation_summary.json`
   - `records/<record_id>/trial_<n>/` for every trial, with transcripts, audit logs, scenario databases, logs, `result.json` and `metrics.json`
   - the `*_failed_attempt_*` directories of conversations that EVA reran
   - the judge prompts and responses (`judge_token_usage/`)
   - a few audio files (`audio_*.wav`) from different domains, so we can listen to the recordings
4. **Your reported scores.** The headline numbers you claim (at least EVA-A and EVA-X pass@1, pooled and per domain), so we can check them against the outputs.
5. **Contact.** A person we can reach with questions during verification, and how you would like the submission to be credited.

Before you share the outputs, remove any API keys, tokens and internal URLs from them.

## 3. How we verify a submission

We check that:

- the commit in the `provenance` block of each `config.json` is on `main`, and the datasets, agent configs, tool modules and prompts match `main` at that commit;
- the patch only adds the integration code for your system and does not change the benchmark;
- every scenario and trial is present, and invalid conversations are accounted for;
- the EVA-A, EVA-X and per-metric scores computed from the per-record `metrics.json` files match the summaries and the scores you reported;
- the transcripts, tool calls and judge outputs of a sample of conversations are consistent with the scores;
- the recordings you shared match their transcripts and sound like the system you described.

We may ask for missing files or for a rerun with a more recent `main`. Once a submission is verified, we add it to the leaderboard with the **Third-Party Evaluated** badge and give the numbers we computed. A submission that does not meet these requirements is not listed.

## 4. How to submit

[Open an issue](https://github.com/ServiceNow/eva/issues/new/choose) titled `Third-party submission: <system name>`, with a short description of the system and a link to the files. Leave out the files themselves if they are confidential and we will arrange a private transfer. You can ask questions before you run in our [Discussions](https://github.com/ServiceNow/eva/discussions).
