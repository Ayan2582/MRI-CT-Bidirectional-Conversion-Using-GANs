"""
model/scripts/agent_supervisor.py
─────────────────────────────────
A Claude agent that watches a training run and decides what to do next.

    python model/scripts/agent_supervisor.py --config exp8_cyclegan.yaml --check-every 5

Run it ON THE GPU MACHINE, from the repo root, inside tmux:
    export ANTHROPIC_API_KEY=sk-ant-...
    tmux new -s sup "python model/scripts/agent_supervisor.py --config exp8_cyclegan.yaml"

Division of labour (the important design choice):
  * THIS SCRIPT owns the training process: launch, kill, fork, relaunch.
  * CLAUDE only reads files (metrics.csv, train_log.jsonl, sample PNGs) and
    calls ONE tool, `decide`, with an action from a fixed whitelist.
  Claude never gets a shell, so a bad judgement costs at most one forked run.

Why "fork" instead of "change in place": the trainer stores the config hash in
the checkpoint and, on a mismatch, logs CONFIG MISMATCH and carries on — so
metrics.csv would silently mix two hyper-parameter sets. A fork resumes the
parent's last.pt into a NEW run dir, so every metrics.csv stays one config.
n_epochs is never touched (the LR schedule is defined against it).
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from typing import Any

from claude_agent_sdk import (ClaudeAgentOptions, ResultMessage, create_sdk_mcp_server,
                              query, tool)

# ── Guardrails ────────────────────────────────────────────────────────────────
ALLOWED_OVERRIDES = {                       # key -> (min, max) or allowed values
    "loss.lambda_cycle": (1.0, 20.0),
    "loss.lambda_identity": (0.0, 1.0),     # fraction of lambda_cycle (see base.yaml)
    "stabilizers.ttur.enabled": (True, False),
    "stabilizers.ttur.lr_d": (1e-5, 4e-4),
    "stabilizers.diffaug.enabled": (True, False),
    "stabilizers.r1.enabled": (True, False),
}
MAX_FORKS = 2                               # after this, only continue / stop

SYSTEM_PROMPT = """You supervise a bidirectional MRI<->CT CycleGAN training run.
Every check you read the run directory and call the `decide` tool EXACTLY once.

Read, in order: metrics.csv (every column, all epochs), the newest PNGs in
samples/, and agent_decisions.jsonl (your own earlier calls — do not flip-flop).

Healthy vs. unhealthy, for THIS model:
- D_acc_real and D_acc_fake both pinned near 1.0 for several epochs: D is winning,
  G gradients vanish. Candidate: ttur with lower lr_d, or diffaug on.
- D_acc near 0.5 with G_GAN flat: normal equilibrium, not a problem.
- G_cycle_A and G_cycle_B diverging from each other: one direction is lagging.
- G_cycle very low but val/mae_norm flat or rising: cycle loss is being satisfied
  by steganography (plausible CT of the WRONG anatomy). Confirm on the sample
  panels before acting; this is the failure exp8 is most prone to.
- val/mae_norm is the selection metric. A rise for 1-2 epochs is noise; judge
  trends over >= 5 epochs. GAN losses oscillate by design — do not chase them.
- exp8 is EXPECTED to lose to exp1 on mae_norm. Losing is not a reason to act.

Default to `continue`. Only fork when a named failure mode is visible in BOTH the
numbers and the images. Quote the exact numbers (with column names) in `reason`."""


def build_decide_tool(state):
    @tool("decide",
          "Record the supervision decision. action is one of: continue, stop, fork. "
          "overrides: dict of config key -> value, only for fork. reason: evidence.",
          {"action": str, "overrides": dict, "reason": str})
    async def decide(args: dict[str, Any]) -> dict[str, Any]:
        action, overrides = args.get("action"), args.get("overrides") or {}
        err = validate(action, overrides, state)
        if err:
            return {"content": [{"type": "text", "text": f"REJECTED: {err}. Call decide again."}],
                    "is_error": True}
        state["decision"] = {"action": action, "overrides": overrides,
                             "reason": args.get("reason", "")}
        return {"content": [{"type": "text", "text": "recorded"}]}
    return decide


def validate(action, overrides, state):
    if action not in ("continue", "stop", "fork"):
        return f"unknown action {action!r}"
    if action != "fork":
        return None if not overrides else "overrides only allowed with fork"
    if state["forks"] >= MAX_FORKS:
        return f"fork budget ({MAX_FORKS}) used up"
    if not overrides:
        return "fork needs at least one override"
    for key, val in overrides.items():
        if key not in ALLOWED_OVERRIDES:
            return f"{key} is not in the whitelist {sorted(ALLOWED_OVERRIDES)}"
        rule = ALLOWED_OVERRIDES[key]
        if isinstance(rule[0], bool):
            if val not in rule:
                return f"{key} must be true/false"
        elif not (rule[0] <= float(val) <= rule[1]):
            return f"{key}={val} outside [{rule[0]}, {rule[1]}]"
    return None


async def ask_claude(run_dir, state, model):
    state["decision"] = None
    server = create_sdk_mcp_server(name="sup", version="1.0.0",
                                   tools=[build_decide_tool(state)])
    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        cwd=run_dir,
        model=model,
        mcp_servers={"sup": server},
        allowed_tools=["Read", "Glob", "mcp__sup__decide"],
        disallowed_tools=["Bash", "Write", "Edit"],
        permission_mode="dontAsk",          # anything not pre-approved is denied
        max_turns=15,
    )
    async for msg in query(prompt="Check the run now and call decide.", options=options):
        if isinstance(msg, ResultMessage):
            state["cost"] += msg.total_cost_usd or 0.0
    return state["decision"] or {"action": "continue", "overrides": {},
                                 "reason": "agent made no valid decision; defaulting"}


# ── Process control ──────────────────────────────────────────────────────────
def launch(config, run_name, overrides, resume):
    sets = [f"run.name={run_name}"] + [f"{k}={json.dumps(v)}" for k, v in overrides.items()]
    cmd = [sys.executable, "model/scripts/train.py", "--config", config,
           "--resume", resume, "--set", *sets]
    print("LAUNCH:", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd)


def epochs_logged(run_dir):
    path = os.path.join(run_dir, "train_log.jsonl")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None, help="defaults to the config's run.name")
    ap.add_argument("--out-dir", default="model/runs")
    ap.add_argument("--check-every", type=int, default=5, help="epochs between checks")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    args = ap.parse_args()

    run_name = args.run_name or os.path.splitext(os.path.basename(args.config))[0]
    run_dir = os.path.join(args.out_dir, run_name)
    state = {"forks": 0, "cost": 0.0, "decision": None}
    overrides: dict = {}
    proc = launch(args.config, run_name, overrides, "auto")
    next_check = args.check_every

    while proc.poll() is None:
        time.sleep(60)
        if epochs_logged(run_dir) < next_check:
            continue
        next_check += args.check_every

        d = asyncio.run(ask_claude(run_dir, state, args.model))
        d.update(epoch=epochs_logged(run_dir), run=run_name, total_cost_usd=round(state["cost"], 3))
        with open(os.path.join(run_dir, "agent_decisions.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(d) + "\n")
        print("DECISION:", json.dumps(d), flush=True)

        if d["action"] == "stop":
            proc.terminate(); proc.wait()
            break
        if d["action"] == "fork":
            proc.terminate(); proc.wait()      # last.pt is saved every epoch
            parent_ckpt = os.path.join(run_dir, "checkpoints", "last.pt")
            state["forks"] += 1
            overrides = {**overrides, **d["overrides"]}
            run_name = f"{run_name}_fork{state['forks']}"
            run_dir = os.path.join(args.out_dir, run_name)
            proc = launch(args.config, run_name, overrides, parent_ckpt)
            next_check = epochs_logged(run_dir) + args.check_every

    print(f"done. supervisor API cost ${state['cost']:.2f}", flush=True)


if __name__ == "__main__":
    main()
