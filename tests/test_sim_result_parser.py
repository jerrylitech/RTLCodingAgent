"""CPU tests for cocotb simulator log summary parsing."""

from __future__ import annotations

from rtlcodingagent.sandbox.sim_result_parser import sim_outcome


def test_parses_cocotb_summary_passes_without_failures():
    log = "** TEST **\n** TESTS=3 PASS=3 FAIL=0 SKIP=0 **\n"
    assert sim_outcome(0, log) == (True, 3, 0)


def test_parses_cocotb_summary_failures_even_with_zero_fail_token():
    log = "** test_x FAIL **\n** TESTS=3 PASS=2 FAIL=1 SKIP=0 **\n"
    assert sim_outcome(2, log) == (False, 3, 1)


def test_falls_back_when_summary_missing():
    assert sim_outcome(0, "PASS\n") == (True, 1, 0)
    assert sim_outcome(0, "FAIL\n") == (False, 0, 1)


def test_sandbox_run_timeout_kills_process_group_without_pipe_hang(tmp_path):
    import sys
    import time

    from rtlcodingagent.sandbox.server import _run

    script = (
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "time.sleep(60)"
    )
    t0 = time.monotonic()
    rc, log = _run([sys.executable, "-c", script], tmp_path, timeout=0.5)
    elapsed = time.monotonic() - t0
    assert rc == 124
    assert "timeout" in log
    assert elapsed < 15.0

    rc_ok, out = _run([sys.executable, "-c", "print('ok')"], tmp_path, timeout=5)
    assert rc_ok == 0 and out.strip() == "ok"
