"""Person 2 Colab job: one run does setup, data and event checks, gates, registered Baseline 5 training,
Pass 1 (v4 primary; v1 to v3 alongside), closed-loop error, R4 and R5 (exploratory), a report, and a
commit of its own results to person2/baselines. See Jobs/colab/README.md for the one-time setup and the
exact Colab cell.

Runs inside the Colab kernel with %run (it needs google.colab for Drive and the Secret). This file uses
the standard library only; every computation runs in a fresh interpreter (Jobs/colab/person2_stages.py,
phantomjam.train_baseline5), so the requirement pins installed in S0 are the versions used.

    %run /content/person2_job.py [--smoke] [--resume RUN_ID] [--run-id ID]
                                 [--drive-root /content/drive/MyDrive/phantomjam] [--branch person2/baselines]

Stages: S0 setup, S1 data, S2 events, S3 gates, S4 train registered B5, S5 replay and Pass 1, S6
closed-loop error, S7 R4 and R5, S8 report and commit. Each writes stage_<n>.done in
<drive-root>/runs/<run-id>/; --resume skips stages that are done (S0 to S2 build state in /content, so
after a runtime reset they run again, at the commit recorded in env.json). On any failure the job writes
FAILED.md there and stops without committing. --smoke: 1 epoch per type, 3 test pairs per version,
2 closed-loop windows per type; writes to Drive only and never commits.

The GitHub token comes from the Colab Secret GITHUB_PUSH_TOKEN. It is never printed or written to disk.
git reads it through GIT_ASKPASS from an environment variable of that one git process; the remote URL
never contains it (it is set to the tokenless URL again after every authenticated call).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

REPO_SLUG = "subhisabharwal/phantom-jam-gns"
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
CLONE = Path("/content/phantom-jam-gns")
LOCAL = Path("/content/p2_local")
TYPES = ["human", "ACC-min", "ACC-max"]
STAGE_NAMES = {0: "setup", 1: "data", 2: "events", 3: "gates", 4: "train registered B5",
               5: "replay and Pass 1", 6: "closed-loop error", 7: "R4 and R5", 8: "report and commit"}
LOCAL_STAGES = (0, 1, 2)          # build state in /content; rerun after a runtime reset
COMMIT_PATHS = ["Results/models/baseline5_registered", "Results/baselines_scores", "Results/closed_loop",
                "Results/exploratory"]
MAX_BYTES = 5 * 2 ** 20


class StageError(Exception):
    def __init__(self, msg, output_tail=""):
        super().__init__(msg)
        self.output_tail = output_tail


class Job:
    def __init__(self, args):
        self.args = args
        self.smoke = args.smoke
        self.run_id = args.resume or args.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if self.smoke and not args.resume and not self.run_id.endswith("_smoke"):
            self.run_id += "_smoke"
        self.drive_root = Path(args.drive_root)
        self.run_dir = self.drive_root / "runs" / self.run_id
        self.out = self.run_dir / "out"              # repo-relative outputs (Results/..., Docs/...)
        self.gates = self.run_dir / "gates"
        self.tmp = LOCAL / "tmp"
        self._token = None
        self._lock = threading.Lock()
        self.notes: list[str] = []
        self.current = None

    # ------------------------------------------------------------ logging and commands
    def log(self, msg: str) -> None:
        msg = self.redact(str(msg))
        line = f"[{dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            print(line, flush=True)
            with open(self.run_dir / "run_log.txt", "a") as fh:
                fh.write(line + "\n")

    def redact(self, s: str) -> str:
        return s.replace(self._token, "***") if self._token else s

    def run(self, cmd, cwd=CLONE, env=None, prefix="", check=True) -> str:
        """Run a command, stream its output to the log, return the output (for failure reports)."""
        self.log(f"$ {' '.join(map(str, cmd))}")
        p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        lines = []
        for line in p.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            self.log(prefix + line)
        code = p.wait()
        out = "\n".join(lines)
        if check and code != 0:
            raise StageError(f"command failed with exit code {code}: {' '.join(map(str, cmd))}",
                             self.redact("\n".join(lines[-120:])))
        return out

    def py_env(self, extra=None) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in ("P2_GIT_TOKEN",)}
        env["PYTHONPATH"] = str(CLONE / "Src")
        env["PYTHONUNBUFFERED"] = "1"
        env["MPLBACKEND"] = "Agg"
        env.update(extra or {})
        return env

    def stage_cmd(self, stage: str) -> list:
        cmd = [sys.executable, "-u", str(CLONE / "Jobs/colab/person2_stages.py"), stage,
               "--out-root", self.out, "--gates", self.gates, "--tmp", self.tmp,
               "--run-id", self.run_id, "--run-dir", self.run_dir]
        return cmd + (["--smoke"] if self.smoke else [])

    # ------------------------------------------------------------ git with the token
    def token(self) -> str:
        if self._token is None:
            from google.colab import userdata
            tok = userdata.get("GITHUB_PUSH_TOKEN")
            if not tok:
                raise StageError("Colab Secret GITHUB_PUSH_TOKEN is empty or not shared with this notebook")
            self._token = tok
        return self._token

    def git_auth(self, *args, cwd=CLONE, check=True) -> str:
        LOCAL.mkdir(parents=True, exist_ok=True)
        askpass = LOCAL / "askpass.sh"
        askpass.write_text('#!/bin/sh\ncase "$1" in\n  *sername*) printf "%s\\n" x-access-token ;;\n'
                           '  *) printf "%s\\n" "$P2_GIT_TOKEN" ;;\nesac\n')
        askpass.chmod(0o700)
        env = {k: v for k, v in os.environ.items()}
        env.update({"GIT_ASKPASS": str(askpass), "GIT_TERMINAL_PROMPT": "0", "P2_GIT_TOKEN": self.token()})
        try:
            return self.run(["git", "-c", "credential.helper=", *args], cwd=cwd, env=env, check=check)
        finally:
            if (cwd / ".git").exists():
                subprocess.run(["git", "remote", "set-url", "origin", REPO_URL], cwd=cwd, check=False)

    def git(self, *args, check=True) -> str:
        return self.run(["git", *args], check=check)

    def git_out(self, *args) -> str:
        return subprocess.run(["git", *args], cwd=CLONE, check=True, capture_output=True, text=True).stdout.strip()

    # ------------------------------------------------------------ stages
    def local_ok(self, n: int) -> bool:
        return (LOCAL / f"stage_{n}.{self.run_id}.ok").exists()

    def stage(self, n: int, fn) -> None:
        done = self.run_dir / f"stage_{n}.done"
        self.current = n
        if done.exists() and (n not in LOCAL_STAGES or self.local_ok(n)):
            self.log(f"S{n} {STAGE_NAMES[n]}: done earlier, skipped")
            self.timing(n, None, "skipped (done)")
            return
        if done.exists():
            self.log(f"S{n} {STAGE_NAMES[n]}: done earlier but /content state is missing; running again")
        self.log(f"===== S{n} {STAGE_NAMES[n]} =====")
        t0 = time.time()
        fn()
        secs = time.time() - t0
        done.write_text(json.dumps({"finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                    "seconds": secs}))
        if n in LOCAL_STAGES:
            (LOCAL / f"stage_{n}.{self.run_id}.ok").write_text("ok")
        self.timing(n, secs, "ran")
        self.log(f"S{n} done in {secs:.0f} s")

    def timing(self, n, secs, status) -> None:
        f = self.run_dir / "timings.json"
        t = json.loads(f.read_text()) if f.exists() else {}
        key = f"S{n} {STAGE_NAMES[n]}"
        prev = t.get(key, {})
        if secs is None:
            prev = {**prev, "status": prev.get("status", "") + (" / " if prev else "") + status}
        else:
            prev = {"seconds": secs, "status": status}
        t[key] = prev
        f.write_text(json.dumps(t, indent=1))

    def s0(self) -> None:
        LOCAL.mkdir(parents=True, exist_ok=True)
        env_file = self.run_dir / "env.json"
        prev = json.loads(env_file.read_text()) if env_file.exists() else {}
        if CLONE.exists():
            shutil.rmtree(CLONE)
        self.git_auth("clone", "--branch", self.args.branch, REPO_URL, str(CLONE), cwd=Path("/content"))
        self.run(["git", "remote", "set-url", "origin", REPO_URL])
        if prev.get("clone_head"):
            self.log(f"resume: resetting the clone to the recorded HEAD {prev['clone_head']}")
            self.git("reset", "--hard", prev["clone_head"])
        name = self.git_out("log", "-1", "--format=%an")
        email = self.git_out("log", "-1", "--format=%ae")
        self.git("config", "user.name", name)
        self.git("config", "user.email", email)
        reqs = [ln.strip() for ln in (CLONE / "requirements.txt").read_text().splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
        pins = [r for r in reqs if not r.lower().startswith("torch")]
        self.run([sys.executable, "-m", "pip", "install", "-q", *pins], cwd=Path("/content"))
        self.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(CLONE)])
        probe = (
            "import json, platform, os, importlib\n"
            "d = {'python': platform.python_version(), 'cpu_count': os.cpu_count()}\n"
            "for m, k in [('numpy','numpy'),('scipy','scipy'),('pandas','pandas'),('pyarrow','pyarrow'),"
            "('matplotlib','matplotlib'),('pytest','pytest'),('sklearn','sklearn'),('torch','torch')]:\n"
            "    try: d[k] = importlib.import_module(m).__version__\n"
            "    except Exception as e: d[k] = 'MISSING: ' + type(e).__name__\n"
            "import torch\n"
            "d['torch_cuda'] = torch.version.cuda\n"
            "d['cuda_available'] = torch.cuda.is_available()\n"
            "d['gpu_name'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None\n"
            "print('ENVJSON' + json.dumps(d))\n")
        out = self.run([sys.executable, "-c", probe], env=self.py_env())
        env = json.loads(next(ln for ln in out.splitlines() if ln.startswith("ENVJSON"))[7:])
        if str(env.get("sklearn", "")).startswith("MISSING"):
            self.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn"], cwd=Path("/content"))
            self.notes.append("scikit-learn was not installed; installed the latest (baselines_12 imports it; "
                              "it is not in requirements.txt)")
            out = self.run([sys.executable, "-c", probe], env=self.py_env())
            env = json.loads(next(ln for ln in out.splitlines() if ln.startswith("ENVJSON"))[7:])
        env.update({"clone_head": self.git_out("rev-parse", "HEAD"), "branch": self.args.branch,
                    "run_id": self.run_id, "smoke": self.smoke,
                    "job_file_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "clone_job_file_sha256": hashlib.sha256(
                        (CLONE / "Jobs/colab/person2_job.py").read_bytes()).hexdigest(),
                    "utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        if env["job_file_sha256"] != env["clone_job_file_sha256"]:
            self.notes.append("the job file that ran differs from Jobs/colab/person2_job.py at the clone HEAD "
                              "(fetch the cell's copy again)")
            self.log("WARNING: running job file differs from the clone's copy")
        try:
            env["nvidia_smi"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            env["nvidia_smi"] = None
        if not env.get("cuda_available"):
            self.notes.append("no GPU in this runtime: registered B5 trained on CPU (slower; a CPU run differs "
                              "from a GPU run at float precision)")
            self.log("WARNING: no GPU visible; S4 will train on CPU")
        if prev:
            env["first_run_env"] = {k: prev.get(k) for k in ("clone_head", "utc", "gpu_name", "torch")}
            (self.run_dir / f"env_resume_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.json").write_text(
                json.dumps(env, indent=1))
            if prev.get("clone_head") != env["clone_head"]:
                raise StageError("resume: clone HEAD differs from the recorded one")
        else:
            env_file.write_text(json.dumps(env, indent=1))
        self.log("env: " + json.dumps({k: env.get(k) for k in ("python", "numpy", "pandas", "torch",
                                                              "torch_cuda", "gpu_name", "clone_head")}))

    def s1(self) -> None:
        src = self.drive_root / "Data"
        if not src.exists():
            raise StageError(f"{src} does not exist; put the Data folder there (see Jobs/colab/README.md)")
        self.log(f"copying {src} -> {CLONE / 'Data'}")
        shutil.copytree(src, CLONE / "Data", dirs_exist_ok=True)
        raw = CLONE / "Data/raw/astazero"
        n_raw = sum(1 for p in raw.rglob("*") if p.is_file()) if raw.exists() else 0
        if n_raw != 13:
            self.log(f"Data/raw/astazero has {n_raw} files (13 expected): downloading the missing ones "
                     "with phantomjam.download")
            self.run([sys.executable, "-m", "phantomjam.download", "--campaign", "astazero"],
                     env=self.py_env())
            dst = src / "raw/astazero"
            self.log(f"saving the download to {dst} for later runs")
            shutil.copytree(raw, dst, dirs_exist_ok=True)
            self.notes.append(f"raw/astazero on Drive had {n_raw} of 13 files; the rest were downloaded from "
                              "the JRC server and copied to <drive-root>/Data/raw/astazero")
        self.run(self.stage_cmd("s1"), env=self.py_env())

    def s2(self) -> None:
        self.run(self.stage_cmd("s2"), env=self.py_env())

    def s3(self) -> None:
        self.run(self.stage_cmd("s3"), env=self.py_env())

    def s4(self) -> None:
        out = self.out / "Results/models/baseline5_registered"
        out.mkdir(parents=True, exist_ok=True)
        todo = [t for t in TYPES if not (self.run_dir / f"b5_{t}.done").exists()]
        for t in TYPES:
            if t not in todo:
                self.log(f"B5 {t}: finished earlier, skipped")
        if not todo:
            return
        threads = max(1, (os.cpu_count() or 2) // len(todo))
        env = self.py_env({"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)})
        procs = {}
        for t in todo:
            d = LOCAL / "b5" / t
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
            cmd = [sys.executable, "-u", "-m", "phantomjam.train_baseline5", "--types", t, "--out", str(d)]
            if self.smoke:
                cmd += ["--epochs", "1"]
            self.log(f"$ {' '.join(cmd)}  (OMP_NUM_THREADS={threads})")
            p = subprocess.Popen(cmd, cwd=CLONE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            tail: list[str] = []
            logf = open(self.run_dir / f"b5_train_{t}.log", "a")

            def pump(p=p, t=t, tail=tail, logf=logf):
                for line in p.stdout:
                    line = line.rstrip("\n")
                    tail.append(line)
                    del tail[:-120]
                    logf.write(line + "\n")
                    logf.flush()
                    self.log(f"[B5 {t}] {line}")
            th = threading.Thread(target=pump, daemon=True)
            th.start()
            procs[t] = (p, th, tail, logf, d, time.time())
        failed = {}
        while procs:
            for t in list(procs):
                p, th, tail, logf, d, t0 = procs[t]
                if p.poll() is None:
                    continue
                th.join()
                logf.close()
                del procs[t]
                if p.returncode != 0:
                    failed[t] = "\n".join(tail)
                    self.log(f"B5 {t}: FAILED with exit code {p.returncode}")
                    continue
                for f in (f"{t}_seed_0.pt", f"{t}_seed_0.csv", f"run_record_{t}.json"):
                    shutil.copy2(d / f, out / f)
                (self.run_dir / f"b5_{t}.done").write_text(json.dumps({"seconds": time.time() - t0}))
                self.log(f"B5 {t}: finished in {time.time() - t0:.0f} s; saved to {out}")
            time.sleep(5)
        if failed:
            raise StageError(f"B5 training failed for {sorted(failed)}",
                             "\n\n".join(f"--- {t} ---\n{x}" for t, x in failed.items()))

    def s5(self) -> None:
        self.run(self.stage_cmd("s5"), env=self.py_env())

    def s6(self) -> None:
        self.run(self.stage_cmd("s6"), env=self.py_env())

    def s7(self) -> None:
        self.run(self.stage_cmd("s7"), env=self.py_env())

    def s8(self) -> None:
        self.save_config()
        self.run(self.stage_cmd("report"), env=self.py_env())
        report = self.out / "Docs" / f"colab_run_{self.run_id}.md"
        shutil.copy2(report, self.run_dir / report.name)
        if self.smoke:
            self.log("smoke run: report and tables are on Drive only; nothing is committed")
            return
        # outputs into the clone
        for rel in COMMIT_PATHS:
            src = self.out / rel
            if src.exists():
                shutil.copytree(src, CLONE / rel, dirs_exist_ok=True)
        shutil.copy2(report, CLONE / "Docs" / report.name)
        prog = CLONE / "Docs/person2_progress.md"
        text = prog.read_text()
        n = 1 + max([int(x.split(".")[1].split()[0]) for x in text.splitlines()
                     if x.startswith("### 8.") and x.split(".")[1].split()[0].isdigit()] or [0])
        sect = (self.out / "progress_section.md").read_text().replace("### 8.N ", f"### 8.{n} ", 1)
        prog.write_text(text.rstrip("\n") + "\n\n" + sect.rstrip("\n") + "\n")
        paths = COMMIT_PATHS + [f"Docs/{report.name}", "Docs/person2_progress.md"]
        self.git("add", "--", *[p for p in paths if (CLONE / p).exists()])
        staged = self.git_out("diff", "--cached", "--name-only").splitlines()
        bad = [f for f in staged if f.startswith(("Data/", ".venv/"))]
        big = [f for f in staged if (CLONE / f).exists() and (CLONE / f).stat().st_size > MAX_BYTES]
        self.log(f"staged {len(staged)} files; Data/venv: {bad or 'none'}; over 5 MB: {big or 'none'}")
        status = self.git_out("status", "--porcelain")
        self.log("git status --porcelain:\n" + status)
        other = [ln for ln in status.splitlines() if not ln.startswith(("A ", "M ")) and ln.strip()]
        if other:
            self.log(f"WARNING: other changes in the clone, not committed: {other}")
        if bad or big:
            raise StageError(f"refusing to commit: Data/venv files {bad}, files over 5 MB {big}")
        msg = (f"Colab run {self.run_id}: registered Baseline 5, Pass 1 v1-v4, closed-loop error, R4/R5\n\n"
               f"Written by Jobs/colab/person2_job.py. Registered B5 (seed 0, one per type) trained on "
               f"Colab; Pass 1 on v4 (primary, amended analysis (3)) and v3, v2, v1 reported alongside; "
               f"closed-loop error, R4 and R5 exploratory (definitions proposed 1 Dec 2026, not agreed). "
               f"Report: Docs/{report.name}.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n")
        (LOCAL / "commit_msg.txt").write_text(msg)
        self.git("commit", "-F", str(LOCAL / "commit_msg.txt"))
        commit = self.git_out("rev-parse", "HEAD")
        outcome = {"commit": commit}
        target = self.args.branch
        try:
            self.git_auth("pull", "--rebase", "origin", self.args.branch)
        except StageError as e:
            self.log(f"pull --rebase failed: {e}")
            self.git("rebase", "--abort", check=False)
            target = f"colab/{self.run_id}"
        if target == self.args.branch:
            try:
                self.git_auth("push", "origin", f"HEAD:refs/heads/{self.args.branch}")
            except StageError as e:
                self.log(f"push to {self.args.branch} rejected: {e}")
                target = f"colab/{self.run_id}"
        if target != self.args.branch:
            self.git_auth("push", "origin", f"HEAD:refs/heads/{target}")
        outcome.update({"pushed_to": target, "head_after": self.git_out("rev-parse", "HEAD"),
                        "fell_back": target != self.args.branch})
        (self.run_dir / "push.json").write_text(json.dumps(outcome, indent=1))
        with open(self.run_dir / report.name, "a") as fh:
            fh.write("\n## Commit and push (added after the commit; Drive copy only)\n\n"
                     f"- Commit: `{outcome['head_after']}`\n- Pushed to: `{target}`\n")
            if outcome["fell_back"]:
                fh.write(f"- The rebase on origin/{self.args.branch} conflicted or the push was rejected, so the "
                         f"results were pushed to the branch `{target}` instead. Merge it by hand.\n")
        self.log(f"pushed {outcome['head_after']} to {target}")

    # ------------------------------------------------------------ driver
    def save_config(self) -> None:
        f = self.run_dir / "run_config.json"
        cfg = json.loads(f.read_text()) if f.exists() else {}
        cfg.setdefault("argv", sys.argv[1:])
        cfg.setdefault("smoke", self.smoke)
        cfg["runtime_notes"] = sorted(set(cfg.get("runtime_notes", []) + self.notes))
        f.write_text(json.dumps(cfg, indent=1))

    def main(self) -> None:
        from google.colab import drive          # Drive first: the run folder lives there
        drive.mount("/content/drive")
        if not self.drive_root.exists():
            raise SystemExit(f"{self.drive_root} does not exist on Drive (see Jobs/colab/README.md)")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.gates.mkdir(parents=True, exist_ok=True)
        cfgf = self.run_dir / "run_config.json"
        if cfgf.exists():
            prev = json.loads(cfgf.read_text())
            if self.args.resume and prev.get("smoke") != self.smoke:
                self.smoke = bool(prev.get("smoke"))
                self.notes.append(f"resume: --smoke taken from the original run ({self.smoke})")
        failed = self.run_dir / "FAILED.md"
        if failed.exists():
            failed.rename(self.run_dir / f"FAILED_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.md")
        self.log(f"run {self.run_id} ({'smoke' if self.smoke else 'full'}), folder {self.run_dir}")
        if self.args.resume:
            self.notes.append(f"resumed at {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC")
        self.save_config()
        try:
            for n, fn in ((0, self.s0), (1, self.s1), (2, self.s2), (3, self.s3), (4, self.s4),
                          (5, self.s5), (6, self.s6), (7, self.s7), (8, self.s8)):
                self.stage(n, fn)
                self.save_config()
        except BaseException as e:      # noqa: BLE001 -- every failure is reported, then re-raised
            tb = self.redact(traceback.format_exc())
            tail = getattr(e, "output_tail", "")
            n = self.current
            committed = ("Nothing was committed." if n != 8 else
                         "S8 may have made a local commit in /content/phantom-jam-gns before failing; nothing "
                         "was pushed unless push.json exists in this folder.")
            (self.run_dir / "FAILED.md").write_text(
                f"# FAILED: run {self.run_id}\n\nStage: S{n} {STAGE_NAMES.get(n, '?')}\n\n"
                f"Error: {self.redact(str(e))}\n\n{committed}\n\n## Traceback\n\n```\n{tb}\n```\n\n"
                f"## Last output of the failing command\n\n```\n{tail}\n```\n\n"
                f"Fix the cause, then run the cell again with `--resume {self.run_id}` (finished stages are "
                f"skipped).\n")
            self.log(f"FAILED in S{n}: {e}. See {self.run_dir / 'FAILED.md'}")
            self.save_config()
            raise SystemExit(1)
        self.log(f"run {self.run_id} finished. Report: {self.run_dir / f'colab_run_{self.run_id}.md'}")


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Person 2 Colab job")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/phantomjam")
    ap.add_argument("--branch", default="person2/baselines")
    ap.add_argument("--run-id", default=None, help="default: UTC time stamp (+ _smoke)")
    ap.add_argument("--resume", default=None, metavar="RUN_ID")
    ap.add_argument("--smoke", action="store_true")
    a, _ = ap.parse_known_args(argv)
    return a


if __name__ == "__main__":
    Job(parse()).main()
