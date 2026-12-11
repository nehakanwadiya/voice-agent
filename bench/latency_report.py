"""Turn the live timing log (logs/events.jsonl) into a latency table.

Every answer the agent gives logs how long each stage took, counted from t0,
the moment the user stopped speaking. Barge-ins log how fast the sound
stopped. This script summarises a live session, so anyone can measure the
agent on their own machine:

    python bench/latency_report.py                  # whole log
    python bench/latency_report.py --last 20        # the 20 most recent answers
    python bench/latency_report.py --out bench/results/live_latency.md

Only numbers are printed; transcripts in the log stay private.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STAGES = [("End of turn decided", "end_of_turn_ms"), ("Transcript ready", "stt_final_ms"),
          ("First token", "vlm_first_token_ms"), ("First clause", "first_clause_ms"),
          ("First audio sent (TTFAB)", "first_audio_ms")]


def row(label, values):
    values = [v for v in values if v is not None]
    if not values:
        return f"| {label} | - | - | - | 0 |"
    p = lambda q: round(float(np.percentile(values, q)))
    return f"| {label} | {p(50)} | {p(90)} | {max(values)} | {len(values)} |"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(ROOT / "logs" / "events.jsonl"))
    parser.add_argument("--last", type=int, default=0, help="only the most recent N answers")
    parser.add_argument("--out", default=None, help="also write the table to this .md file")
    args = parser.parse_args()

    events = [json.loads(line) for line in Path(args.log).read_text().splitlines() if line.strip()]
    answers = [e for e in events if e["event"] == "response_done"]
    stops = [e for e in events if e["event"] == "barge_in_stopped" and e.get("was_playing")]
    heard = [e for e in events if e["event"] == "playback_started"]
    if args.last:
        answers, stops, heard = answers[-args.last:], stops[-args.last:], heard[-args.last:]

    lines = [f"# Live latency ({len(answers)} answers, {len(stops)} barge-ins)", "",
             "Milliseconds after the user stopped speaking (answers) or started speaking (barge-in).", "",
             "| Stage | p50 | p90 | max | n |", "|---|---|---|---|---|"]
    lines += [row(label, [a.get(key) for a in answers]) for label, key in STAGES]
    lines.append(row("First audio heard in the browser", [h.get("heard_after_t0_ms") for h in heard]))
    lines.append(row("Barge-in: sound stopped (heard)", [s.get("heard_stopped_ms") for s in stops]))
    under = sum(a.get("first_audio_ms", 1e9) < 500 for a in answers)
    lines += ["", f"Answers with first audio under 500 ms: {under}/{len(answers)}."]
    md = "\n".join(lines) + "\n"
    print(md)
    if args.out:
        Path(args.out).write_text(md)


if __name__ == "__main__":
    main()
