"""Mandatory gripper logs, and the running file of every run in Git (Hunter, 2026-11-29).

- `write_info`: run_info.json beside a run's logs (computer, operator, command, commit). Written at connect.
- `problem`: why torque may not go on (a log that is not open or does not write, or a full disk), or None. The driver
  refuses torque on with it. A log that fails DURING a run is announced, and the next startup refuses: every fault
  releases, so stopping there would drop what is held.
- `rows`: one row per gripper per run, read from the event logs on disk. So a run that was killed gets its row later, and
  runs from before this module are included.
- `sync`: adds the missing rows to docs/umi_gripper_runs.tsv on origin/main. It builds one commit on top of origin/main
  with git plumbing and a temporary index, so it never touches the checkout, the index or the branch, and never forces.
- `launch_sync`: runs `sync` in its own process, after the grippers are released (pair.close). Never blocks an exit.

    python3 -m henry_policy.deploy.umi_gripper.runlog --dry-run      # print the rows that would be added
    python3 -m henry_policy.deploy.umi_gripper.runlog                # add and push them

Sim runs never appear. The raw logs (about 1 MB a minute) stay on the computer that ran them, in the row's `run_dir`.
Standard library only.
"""
import csv
import fcntl
import getpass
import glob
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RUNNING_FILE = "docs/umi_gripper_runs.tsv"
BASE_REF = "refs/gripper-runs/base"
SYNC_LOG = os.path.join("runs", "umi_gripper", "runlog_sync.txt")
MIN_FREE_BYTES = 500 * 1000 * 1000
IDLE_S = 120.0                           # no "closed" event, but the logs were still this long: the run is over
COLUMNS = ("start_utc", "host", "gripper", "result", "detail", "contact_deg", "contact_expected", "servo1_minus_enc",
           "servo2_minus_enc", "encoder_L", "encoder_R", "contact_servo1_minus_enc", "contact_servo2_minus_enc",
           "armed", "minutes", "operator", "commit", "command", "run_dir")
KEY = ("run_dir", "gripper", "start_utc")  # not the host: a run folder copied to another computer is the same run


def _git(repo, *args, env=None, data=None, timeout=60, strict=False):
    r = subprocess.run(["git", "-C", repo, *args], input=data, capture_output=True, timeout=timeout,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0", **(env or {})})
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r.stdout.decode() if strict else r.stdout.decode(errors="replace")


def _quiet(f, default=""):
    try:
        return f()
    except Exception:
        return default


def computer(root: str = REPO) -> str:
    """This computer's name, kept in runs/umi_gripper/.computer: macOS changes gethostname() with the network."""
    path = os.path.join(root, "runs", "umi_gripper", ".computer")
    name = _quiet(lambda: open(path).read().strip())
    if not name:
        if sys.platform == "darwin":
            name = _quiet(lambda: subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True,
                                                 timeout=5).stdout.strip())
        name = name or socket.gethostname().split(".")[0]
        _quiet(lambda: (os.makedirs(os.path.dirname(path), exist_ok=True), open(path, "w").write(name + "\n")))
    return name


# ------------------------------------------------------------------------------------------------ while running
def write_info(run_dir: str) -> None:
    """run_info.json, once per run directory. Raises OSError if it cannot be written."""
    path = os.path.join(run_dir, "run_info.json")
    if os.path.exists(path):
        return
    commit = _quiet(lambda: _git(REPO, "rev-parse", "--short=10", "HEAD", timeout=5).strip())
    if commit and _quiet(lambda: _git(REPO, "--no-optional-locks", "status", "--porcelain", "-uno", timeout=5).strip()):
        commit += "+changes"
    info = {"host": computer(), "commit": commit, "started": time.time(), "command": " ".join(sys.argv),
            "operator": _quiet(lambda: _git(REPO, "config", "user.name", timeout=5).strip()) or _quiet(getpass.getuser)}
    with open(path, "w") as f:
        json.dump(info, f, indent=1)


def problem(run_dir: str, events, rawlog, raw_bytes_min: int = 1):
    """Why the logs are not good enough to turn torque on, or None."""
    if events is None or events.closed:
        return "the event log is not open"
    if rawlog is None or rawlog.f is None:
        return "the raw log is not open"
    if rawlog.failed:
        return f"the raw log failed to write ({rawlog.failed})"
    try:
        events.flush()
        os.fsync(events.fileno())
        for what, p in (("event", events.name), ("raw", rawlog.path), ("run info", os.path.join(run_dir, "run_info.json"))):
            if os.path.getsize(p) < raw_bytes_min:
                return f"the {what} log is empty"
        free = shutil.disk_usage(run_dir).free
    except OSError as e:
        return f"a log does not write ({e})"
    if free < MIN_FREE_BYTES:
        return f"only {free / 1e6:.0f} MB free on the disk (needs {MIN_FREE_BYTES / 1e6:.0f})"
    return None


# ------------------------------------------------------------------------------------------------ rows from the logs
def _events(path):
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:                # the last line of a killed run can be cut short
                pass
    return [e for e in out if isinstance(e, dict) and "event" in e and "t" in e]


def _num(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else ""


def row(events_path: str, host: str, root: str):
    """The running file's row for one gripper's event log, or None while that run is still going (or it never
    connected, so there is nothing to say)."""
    d, name = os.path.dirname(events_path), os.path.basename(events_path)[:-len("_events.jsonl")]
    ev = _events(events_path)
    if not ev:
        return None
    files = [events_path, os.path.join(d, f"{name}.raw")]
    newest = max(os.path.getmtime(p) for p in files if os.path.exists(p))
    clean = any(e["event"] == "closed" for e in ev)
    if time.time() - newest < (2.0 if clean else IDLE_S):
        return None
    info = _quiet(lambda: json.load(open(os.path.join(d, "run_info.json"))), {})
    last = lambda kind: next((e for e in reversed(ev) if e["event"] == kind), {})
    first = lambda kind: next((e for e in ev if e["event"] == kind), {})
    check, contact = last("check").get("report", {}), last("contact_check")
    if not check and not contact and not last("connected"):
        return None
    faults = [e for e in ev if e["event"] == "fault"]
    armed = bool(first("armed"))
    if faults:
        f = faults[0]
        det = f.get("details") or {}
        result, detail = f"fault {f.get('reason')}", str(det.get("why") or det or "")
    elif check.get("problems") and not armed:
        result, detail = "problems", "; ".join(check["problems"])
    elif last("log_refused") and not armed:
        result, detail = "refused", "logs: " + str(last("log_refused").get("why"))
    elif armed:
        result, detail = "ok", ""
    else:
        result, detail = "read only", ""
    if not clean:
        result += " (no clean exit)"
    gap = lambda k: (check.get(k) or {}).get("minus_encoder")
    cgap = contact.get("servo_minus_encoder") or {}
    return {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ev[0]["t"])), "host": info.get("host") or host,
            "gripper": name, "result": result, "detail": detail, "contact_deg": _num(contact.get("jaw_deg")),
            "contact_expected": _num(contact.get("expected")), "servo1_minus_enc": _num(gap("servo1")),
            "servo2_minus_enc": _num(gap("servo2")),
            "encoder_L": _num((check.get("encoders") or {}).get("L")),
            "encoder_R": _num((check.get("encoders") or {}).get("R")),
            "contact_servo1_minus_enc": _num(cgap.get("1")), "contact_servo2_minus_enc": _num(cgap.get("2")),
            "armed": "yes" if armed else "no", "minutes": f"{(ev[-1]['t'] - ev[0]['t']) / 60:.1f}",
            "operator": info.get("operator", ""), "commit": info.get("commit", ""), "command": info.get("command", ""),
            "run_dir": os.path.relpath(d, root)}


def rows(root: str = REPO):
    """Every finished real run on this computer, oldest first. Sim run folders end in -sim or are the rehearsals'."""
    host, out = computer(root), []
    for p in glob.glob(os.path.join(root, "runs", "umi_gripper", "*", "*_events.jsonl")) + \
            glob.glob(os.path.join(root, "runs", "precheck", "*", "*_events.jsonl")):
        if os.path.basename(os.path.dirname(p)).endswith("-sim"):
            continue
        r = _quiet(lambda: row(p, host, root), None)
        if r:
            out.append({k: " ".join(str(v).split())[:400] for k, v in r.items()})
    return sorted(out, key=lambda r: r["start_utc"])


# ------------------------------------------------------------------------------------------------ the running file
def _parse(text):
    return list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))


def _line(r):
    return "\t".join(str(r.get(c, "")).replace("\t", " ") for c in COLUMNS) + "\n"


def missing(text: str, local):
    have = {tuple(r.get(k) for k in KEY) for r in _parse(text)} if text else set()
    return [r for r in local if tuple(r[k] for k in KEY) not in have]


def sync(root: str = REPO, remote: str = "origin", branch: str = "main", tries: int = 6, dry: bool = False) -> str:
    """Add this computer's missing rows to the running file on `remote`/`branch`. Returns a one-line report. The push
    is an ordinary one: if someone pushed in between, it starts again from their commit."""
    local = rows(root)
    err = ""
    for i in range(tries):
        # our own ref: FETCH_HEAD belongs to whichever fetch ran last in this checkout (review 2026-11-29)
        _git(root, "fetch", "-q", "--no-tags", "--no-write-fetch-head", "--refmap=", remote,
             f"+refs/heads/{branch}:{BASE_REF}")
        base = _git(root, "rev-parse", BASE_REF).strip()
        text = ""                               # only a file that is really not there counts as empty
        if _git(root, "ls-tree", "--name-only", base, "--", RUNNING_FILE).strip():
            text = _git(root, "show", f"{base}:{RUNNING_FILE}", strict=True)
            if text.split("\n", 1)[0] != "\t".join(COLUMNS):
                raise RuntimeError(f"{RUNNING_FILE} on {branch} has other columns: pull the latest code")
        new = missing(text, local)
        if not new:
            return f"{RUNNING_FILE}: up to date ({len(local)} runs on this computer)"
        if dry:
            return "".join(_line(r) for r in new) + f"{len(new)} rows would be added"
        body = (text if text else "\t".join(COLUMNS) + "\n")
        body += ("" if body.endswith("\n") else "\n") + "".join(_line(r) for r in new)
        index = os.path.join(_git(root, "rev-parse", "--absolute-git-dir").strip(), f"gripper-runs-{os.getpid()}.index")
        env = {"GIT_INDEX_FILE": index}
        try:
            _git(root, "read-tree", base, env=env)
            blob = _git(root, "hash-object", "-w", "--stdin", data=body.encode()).strip()
            _git(root, "update-index", "--add", "--cacheinfo", f"100644,{blob},{RUNNING_FILE}", env=env)
            tree = _git(root, "write-tree", env=env).strip()
        finally:
            _quiet(lambda: os.remove(index))
        n = "1 run" if len(new) == 1 else f"{len(new)} runs"
        msg = f"Gripper runs: {n} on {computer(root)}\n\nAdded by henry_policy/deploy/umi_gripper/runlog.py.\n"
        who = () if _quiet(lambda: _git(root, "config", "user.email").strip()) else (
            "-c", f"user.name={computer(root)}", "-c", "user.email=gripper-runs@localhost")
        commit = _git(root, *who, "commit-tree", tree, "-p", base, data=msg.encode()).strip()
        try:
            _git(root, "push", "-q", remote, f"{commit}:refs/heads/{branch}", timeout=120)
            return f"{RUNNING_FILE}: added {n}"
        except RuntimeError as e:
            err = str(e)
            time.sleep(0.5 + i)
    raise RuntimeError(f"could not push {RUNNING_FILE} after {tries} tries: {err}")


def not_sent(root: str = REPO) -> str:
    """The last sync's error if it failed, else ''. Printed at the next startup, so a computer with no push access
    does not go unnoticed."""
    lines = _quiet(lambda: open(os.path.join(root, SYNC_LOG), errors="replace").read().strip().splitlines(), [])
    last = next((x for x in reversed(lines) if RUNNING_FILE in x or "NOT SENT" in x), "")
    return last if "NOT SENT" in last else ""


def launch_sync(root: str = REPO) -> None:
    """Start `sync` in its own session, at low priority, output to runs/umi_gripper/runlog_sync.txt. Never raises and
    never waits: the caller is on its way out."""
    try:
        log = open(os.path.join(root, SYNC_LOG), "a")
        subprocess.Popen([sys.executable, os.path.abspath(__file__), "--wait", "3"], cwd=root, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, start_new_session=True)
    except Exception as e:
        _quiet(lambda: sys.stderr.write(f"gripper run log not sent to GitHub: {e}\n"))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Add this computer's gripper runs to docs/umi_gripper_runs.tsv on GitHub")
    ap.add_argument("--dry-run", action="store_true", help="print the rows that would be added, push nothing")
    ap.add_argument("--wait", type=float, default=0.0, help="wait this long first (the logs settle)")
    args = ap.parse_args(argv)
    _quiet(lambda: os.nice(10))
    time.sleep(args.wait)
    os.makedirs(os.path.join(REPO, "runs", "umi_gripper"), exist_ok=True)
    lock = open(os.path.join(REPO, "runs", "umi_gripper", ".runlog.lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)         # one at a time on this computer
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        print(stamp, sync(dry=args.dry_run), flush=True)
        return 0
    except Exception as e:
        print(stamp, f"NOT SENT: {e}. The rows are kept on disk and go with the next run.", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
