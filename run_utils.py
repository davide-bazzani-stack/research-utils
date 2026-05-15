import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunResult:
    returncode: int
    elapsed_s: float
    stdout_path: Path
    stderr_path: Path
    ok: bool

def run_code(cmd, run_dir, env=None):
    """
    Run an executable command inside run_dir and capture stdout/stderr logs.

    Returns:
        returncode, elapsed_seconds, stdout_path, stderr_path
    """
    result_root = Path(run_dir)
    stdout_path = result_root / "stdout.log"
    stderr_path = result_root / "stderr.log"

    start = time.time()
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        completed = subprocess.run(
            cmd,
            cwd=str(result_root),
            stdout=out,
            stderr=err,
            check=False,
            env=env,
        )
    elapsed = time.time() - start

    return completed.returncode, elapsed, stdout_path, stderr_path

def run_and_check(cmd, run_dir, env=None, success_markers=None, required_files=None):
    """
    Run cmd in run_dir, capture logs, and return a RunResult with ok=True/False.
    """
    returncode, elapsed, stdout_path, stderr_path = run_code(cmd, run_dir, env=env)
    ok = check_success(
        run_dir,
        returncode,
        success_markers=success_markers,
        required_files=required_files,
    )
    return RunResult(returncode, elapsed, stdout_path, stderr_path, ok)

def check_success(run_dir, returncode, success_markers=None, required_files=None):
    """
    Basic success criteria:
      1) Process exit code is 0
      2) stderr.log is empty
      3) optional required output files exist
      4) optional stdout.log contains one of success_markers
    """
    run_dir = Path(run_dir)

    if returncode != 0:
        return False

    stderr_path = run_dir / "stderr.log"
    if stderr_path.exists() and stderr_path.stat().st_size > 0:
        return False

    if required_files:
        for required_file in required_files:
            if not (run_dir / required_file).exists():
                return False

    if success_markers:
        stdout_path = run_dir / "stdout.log"
        if stdout_path.exists():
            try:
                data = stdout_path.read_bytes()
                tail = data[-4000:].decode(errors="ignore").lower()
                if not any(marker.lower() in tail for marker in success_markers):
                    return False
            except OSError:
                pass

    return True


# Backward-compatible name for the original launcher function.
code_launcher = run_code
