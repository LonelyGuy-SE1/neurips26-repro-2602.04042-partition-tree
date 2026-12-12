#!/usr/bin/env python3
"""End-to-end reproduction: launch, poll, collect, assemble.

One command reproduces the whole artifact set behind this Space:

    hf auth login                 # once, with a token that can run Jobs
    python run_all.py             # ~2-3 h of HF Jobs wall time

What it does
------------
1. launches six Optuna CV jobs on HF Jobs (`hf jobs uv run`, cpu-upgrade):
     digits-1797   PT (300 trials) + CART (200)   <- the paper's Table 3 dataset
     optdigits     PT (400) + CART (200)          <- tra+tes, 5620 rows
     letter        PT (300) + CART (200)
2. polls `hf jobs inspect` until every job is terminal, streaming progress;
3. downloads each job's logs into `logs/run_*.log`;
4. rebuilds `results/verdict.json`, `results/fold_table.csv`,
   `results/summary.md` via `code/build_artifacts.py`;
5. renders `results/figure_fold_logloss.svg` (and a local PNG) via `code/make_figure.py` (uv).

Requirements on the machine that runs it: the `hf` CLI, `uv`, and a Hugging
Face token with Jobs access. Nothing else: the CV scripts carry their own PEP
723 dependency headers, so the compute happens remotely.

Useful flags
------------
  --dry-run          print the commands without spending any quota
  --resume           reuse results/jobs.json and any log that already has a result
  --no-5620          skip the 5620-row variant (paper's 1797 rows + letter only)
  --flavor           HF Jobs flavor (default cpu-upgrade)
  --poll-seconds     poll interval (default 30)
  --trials-scale     multiply every trial count (e.g. 0.25 for a quick check)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
JOBS_FILE = RESULTS / "jobs.json"

# name, dataset flag for run_cv2.py, model, trials
MATRIX = [
    ("digits1797-pt", "digits", "pt", 300),
    ("digits1797-cart", "digits", "cart", 200),
    ("optdigits-pt", "optdigits", "pt", 400),
    ("optdigits-cart", "optdigits", "cart", 200),
    ("letter-pt", "letter", "pt", 300),
    ("letter-cart", "letter", "cart", 200),
]

TERMINAL_OK = {"COMPLETED"}
TERMINAL_BAD = {"ERROR", "CANCELED", "FAILED", "TIMEOUT"}


def hf_bin() -> str:
    for cand in (os.environ.get("HF_BIN"), shutil.which("hf"),
                 str(Path.home() / ".local/bin/hf")):
        if cand and Path(cand).exists():
            return cand
    sys.exit("error: `hf` CLI not found. Install it with `pip install huggingface_hub` "
             "or `curl -LsSf https://hf.co/cli/install.sh | bash`, then `hf auth login`.")


def run(cmd, **kw):
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def check_auth(hf: str) -> str:
    r = run([hf, "auth", "whoami"])
    if r.returncode != 0:
        sys.exit("error: not logged in. Run `hf auth login` first.\n" + (r.stderr or ""))
    m = re.search(r"user=(\S+)", r.stdout)
    user = m.group(1) if m else r.stdout.strip().splitlines()[0]
    print(f"authenticated as {user}")
    return user


def job_id_from(text: str) -> str | None:
    # the CLI prints e.g. "Job started with ID: 6b119de6..." (24 hex chars)
    m = re.search(r"\b([0-9a-f]{24})\b", text)
    return m.group(1) if m else None


def launch(hf: str, name: str, dataset: str, model: str, trials: int,
           flavor: str, timeout: str) -> str:
    cmd = [hf, "jobs", "uv", "run", "--flavor", flavor, "--timeout", timeout,
           "--name", name, "-d", "code/run_cv2.py",
           "--dataset", dataset, "--model", model, "--trials", str(trials)]
    print("  $", " ".join(cmd))
    r = run(cmd, cwd=ROOT)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0:
        raise RuntimeError(f"launch failed for {name}:\n{out}")
    jid = job_id_from(out)
    if not jid:
        raise RuntimeError(f"could not parse job id from:\n{out}")
    print(f"    -> {jid}")
    return jid


def inspect(hf: str, jid: str) -> str:
    r = run([hf, "jobs", "inspect", jid, "--format", "json"])
    if r.returncode != 0:
        return "UNKNOWN"
    try:
        data = json.loads(r.stdout)
        return data[0]["status"]["stage"]
    except Exception:
        return "UNKNOWN"


def collect_log(hf: str, jid: str, name: str) -> Path:
    r = run([hf, "jobs", "logs", jid])
    out = r.stdout or ""
    if r.returncode != 0 and not out:
        out = (r.stderr or "") + "\n"
    LOGS.mkdir(exist_ok=True)
    path = LOGS / f"run_{name}_{jid}.log"
    path.write_text(out)
    return path


def find_result_log(dataset: str, model: str) -> Path | None:
    """Newest archived log for this (dataset, model) with a RESULT_JSON block."""
    best, best_rank, best_stamp = None, -1, ""
    for path in sorted(LOGS.glob("*.log")):
        try:
            t = path.read_text(errors="replace")
            if "RESULT_JSON_BEGIN" not in t:
                continue
            d = json.loads(t.split("RESULT_JSON_BEGIN")[1].split("RESULT_JSON_END")[0])
        except Exception:
            continue
        if d.get("dataset") != dataset or d.get("model") != model:
            continue
        # the paper-era probability path is the one this Space reports for PT
        rank = 1 if d.get("probability_mode") == "raw_piecewise_density" else 0
        stamp = d.get("timestamp_utc", "")
        if (rank, stamp) > (best_rank, best_stamp):
            best, best_rank, best_stamp = path, rank, stamp
    return best


def has_result(path: Path) -> bool:
    try:
        t = path.read_text(errors="replace")
    except OSError:
        return False
    return "RESULT_JSON_BEGIN" in t and "RESULT_JSON_END" in t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flavor", default="cpu-upgrade")
    ap.add_argument("--timeout", default="3h")
    ap.add_argument("--poll-seconds", type=int, default=30)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-5620", action="store_true")
    ap.add_argument("--trials-scale", type=float, default=1.0)
    args = ap.parse_args()

    hf = hf_bin()
    matrix = [m for m in MATRIX if not (args.no_5620 and m[1] == "optdigits")]
    matrix = [(n, d, m, max(1, int(round(t * args.trials_scale)))) for n, d, m, t in matrix]

    if args.dry_run:
        print("dry run - would launch:")
        for name, ds, model, trials in matrix:
            print(f"  {hf} jobs uv run --flavor {args.flavor} --timeout {args.timeout} "
                  f"--name {name} -d code/run_cv2.py --dataset {ds} --model {model} --trials {trials}")
        print("then poll, collect, and run code/build_artifacts.py + code/make_figure.py")
        return

    check_auth(hf)
    RESULTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)

    state = {}
    if args.resume and JOBS_FILE.exists():
        state = json.loads(JOBS_FILE.read_text())
        print(f"resume: {len(state)} job(s) recorded in {JOBS_FILE.name}")

    # --- 1. launch -------------------------------------------------------
    for name, ds, model, trials in matrix:
        if args.resume:
            prev = state.get(name) or {}
            if prev.get("job_id") and not prev.get("archived"):
                log = LOGS / f"run_{name}_{prev['job_id']}.log"
                stage = inspect(hf, prev["job_id"]) if has_result(log) is False else "COMPLETED"
                if has_result(log) or stage in TERMINAL_OK | {"RUNNING"}:
                    print(f"{name}: reusing job {prev['job_id']} ({stage})")
                    continue
            archived = find_result_log(ds, model)
            if archived:
                print(f"{name}: reusing archived result {archived.name}")
                state[name] = {"dataset": ds, "model": model, "trials": trials,
                               "job_id": None, "log": os.path.relpath(archived, ROOT), "archived": True,
                               "status": "COMPLETED"}
                continue
        state[name] = {"dataset": ds, "model": model, "trials": trials,
                       "job_id": launch(hf, name, ds, model, trials, args.flavor, args.timeout)}

    JOBS_FILE.write_text(json.dumps(state, indent=2))

    # --- 2. poll ---------------------------------------------------------
    deadline = time.time() + args.max_hours * 3600
    while True:
        pending = []
        line = []
        for name, _, _, _ in matrix:
            if state[name].get("archived"):
                line.append(f"{name}=ARCHIVED")
                continue
            jid = state[name]["job_id"]
            stage = inspect(hf, jid)
            state[name]["status"] = stage
            line.append(f"{name}={stage}")
            if stage not in TERMINAL_OK | TERMINAL_BAD:
                pending.append(name)
        print(f"[{time.strftime('%H:%M:%S')}] " + "  ".join(line), flush=True)
        JOBS_FILE.write_text(json.dumps(state, indent=2))
        if not pending:
            break
        if time.time() > deadline:
            sys.exit(f"timed out after {args.max_hours}h; jobs still running: {pending}. "
                     f"Re-run with --resume once they finish.")
        time.sleep(args.poll_seconds)

    failed = [n for n, _, _, _ in matrix if state[n]["status"] not in TERMINAL_OK]
    if failed:
        sys.exit(f"jobs failed: {failed}. Inspect with `{hf} jobs inspect <id>`; "
                 f"logs are in logs/.")

    # --- 3. collect ------------------------------------------------------
    for name, _, _, _ in matrix:
        if state[name].get("archived"):
            continue
        jid = state[name]["job_id"]
        path = collect_log(hf, jid, name)
        state[name]["log"] = os.path.relpath(path, ROOT)
        if not has_result(path):
            sys.exit(f"{name}: log {path.name} has no RESULT_JSON block - refusing to "
                     f"assemble a verdict from a missing run.")
        print(f"{name}: {path.name} ok")
    JOBS_FILE.write_text(json.dumps(state, indent=2))

    # --- 4/5. assemble + figure -----------------------------------------
    print("assembling verdict.json / fold_table.csv / summary.md")
    r = run([sys.executable, "code/build_artifacts.py"], cwd=ROOT)
    print(r.stdout.strip() or r.stderr.strip())
    if r.returncode != 0:
        sys.exit("build_artifacts.py failed")

    uv = shutil.which("uv")
    fig_cmd = [uv, "run", "code/make_figure.py"] if uv else [sys.executable, "code/make_figure.py"]
    r = run(fig_cmd, cwd=ROOT)
    print(r.stdout.strip() or r.stderr.strip())
    if r.returncode != 0:
        print("warning: figure step failed (matplotlib missing?). Tables are still built.")

    verdict = json.loads((RESULTS / "verdict.json").read_text())
    print("\n" + "=" * 62)
    print(f"VERDICT: {verdict['verdict'].upper()}")
    print(verdict["verdict_reason"])
    print("=" * 62)
    print("artifacts: results/verdict.json, results/fold_table.csv, "
          "results/summary.md, results/figure_fold_logloss.svg")


if __name__ == "__main__":
    main()
