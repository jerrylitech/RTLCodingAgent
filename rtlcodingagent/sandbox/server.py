"""Sandbox service: compile / sim / ppa behind one contract, instrumented with OTel+Prometheus."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid

from fastapi import FastAPI
from prometheus_client import Counter, Histogram, start_http_server
from pydantic import BaseModel

from rtlcodingagent.sandbox.sim_result_parser import sim_outcome
from rtlcodingagent.sandbox.verilator_coverage import parse_verilator_coverage
from rtlcodingagent.telemetry.opentelemetry_tracing import setup

setup("sandbox")
try:
    start_http_server(int(os.environ.get("SANDBOX_PROM_PORT", "9100")))
except OSError:
    pass
app = FastAPI(title="rtlcodingagent sandbox")

SIM_WALLTIME = Histogram("sandbox_sim_walltime_seconds", "sim walltime", ["simulator"])
SIM_TIMEOUTS = Counter("sandbox_timeouts_total", "timed out runs", ["stage"])
GATE_PASS = Counter("sandbox_gate_pass_total", "gate passes", ["gate"])
_BUNDLED_PPA_DIR = pathlib.Path(__file__).with_name("pdk")
PPA_DIR = pathlib.Path(
    os.environ.get("SANDBOX_PDK_DIR")
    or ("/opt/pdk" if pathlib.Path("/opt/pdk").is_dir() else str(_BUNDLED_PPA_DIR))
)
MAKEFILE_TEMPLATE = pathlib.Path(__file__).with_name("Makefile.cocotb")


class CompileReq(BaseModel):
    sources: dict[str, str]
    top: str = "dut"


class SimReq(CompileReq):
    simulator: str = "icarus"
    timeout_s: float = 60.0
    coverage: bool = False


class PPAReq(CompileReq):
    clock_ns: float = 10.0
    liberty: str = "nangate45"
    activity: str | None = None


def _workdir(sources: dict[str, str]) -> pathlib.Path:
    wd = pathlib.Path(tempfile.mkdtemp(prefix=f"sbx-{uuid.uuid4().hex[:8]}-"))
    for name, content in sources.items():
        (wd / name).write_text(content)
    return wd


def _hdl(sources: dict[str, str]) -> list[str]:
    return [k for k in sources if k.endswith((".v", ".sv", ".vh"))]


def _last_float(line: str) -> float | None:
    for tok in reversed(line.split()):
        if tok.endswith("%"):
            continue
        try:
            return float(tok)
        except ValueError:
            continue
    return None


def _reported_slack(line: str) -> float | None:
    m = re.search(r"(-?\d+(?:\.\d+)?)\s+slack\s+\((?:VIOLATED|MET)\)", line)
    return float(m.group(1)) if m else None


def _run(cmd: list[str], cwd: pathlib.Path, timeout: float) -> tuple[int, str]:
    p = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out or ""
    except subprocess.TimeoutExpired:
        SIM_TIMEOUTS.labels(stage=cmd[0]).inc()
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            p.kill()
        out, _ = p.communicate()
        return 124, (out or "")[-4000:] + "\ntimeout"


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.post("/compile")
def compile_(req: CompileReq) -> dict:
    wd = _workdir(req.sources)
    hdl = _hdl(req.sources)
    try:
        rc, log = _run(["iverilog", "-g2012", "-o", "dut.vvp", *hdl], wd, 30)
        _rc2, log2 = _run(
            ["verilator", "--lint-only", "-Wno-fatal", "--top-module", req.top, *hdl], wd, 30
        )
        parse_errors = log.count("syntax error")
        compile_errors = log.count("error:")
        elab_errors = log2.count("%Error")
        if rc == 0:
            GATE_PASS.labels(gate="compile").inc()
        if rc == 0 and elab_errors == 0:
            GATE_PASS.labels(gate="syntax").inc()
        return {
            "ok": rc == 0,
            "log": (log + log2)[-4000:],
            "simulator": "icarus",
            "parse_ok": parse_errors == 0,
            "parse_errors": parse_errors,
            "elab_ok": elab_errors == 0,
            "elab_errors": elab_errors,
            "compile_errors": compile_errors,
        }
    finally:
        shutil.rmtree(wd, ignore_errors=True)


@app.post("/sim")
def sim(req: SimReq) -> dict:
    wd = _workdir(req.sources)
    shutil.copy(MAKEFILE_TEMPLATE, wd / "Makefile")
    cov_file = wd / "coverage.dat"
    cov_args: list[str] = []
    extra_args = ["-Wno-fatal"] if req.simulator == "verilator" else []
    if req.coverage and req.simulator == "verilator":
        extra_args.append("--coverage")
        cov_args.append(f"SIM_ARGS=+verilator+coverage+file+{cov_file.name}")
    if extra_args:
        cov_args.append(f"EXTRA_ARGS={' '.join(extra_args)}")
    t0 = time.time()
    try:
        test_files = sorted(
            k for k in req.sources if pathlib.PurePosixPath(k).name.startswith("test") and k.endswith(".py")
        )
        if not test_files:
            return {
                "passed": False,
                "tests": 0,
                "failures": 0,
                "walltime_s": 0.0,
                "log": "No test*.py testbench file provided in sources",
                "simulator": req.simulator,
                "semantic_mode": "4-state" if req.simulator == "icarus" else "2-state",
                "coverage": None,
            }
        rc, log = _run(
            [
                "make",
                "-f",
                "Makefile",
                f"SIM={req.simulator}",
                f"TOPLEVEL={req.top}",
                f"MODULE={pathlib.Path(test_files[0]).stem}",
                f"VERILOG_SOURCES={' '.join(_hdl(req.sources))}",
                *cov_args,
            ],
            wd,
            req.timeout_s,
        )
        wall = time.time() - t0
        SIM_WALLTIME.labels(simulator=req.simulator).observe(wall)
        passed, tests, failures = sim_outcome(rc, log)
        if passed:
            GATE_PASS.labels(gate="sim").inc()
        coverage = parse_verilator_coverage(cov_file) if cov_args else None
        return {
            "passed": passed,
            "tests": tests,
            "failures": failures,
            "walltime_s": wall,
            "log": log[-4000:],
            "simulator": req.simulator,
            "semantic_mode": "4-state" if req.simulator == "icarus" else "2-state",
            "coverage": coverage,
        }
    finally:
        shutil.rmtree(wd, ignore_errors=True)


@app.post("/ppa")
def ppa(req: PPAReq) -> dict:
    wd = _workdir(req.sources)
    lib = PPA_DIR / req.liberty / "typical.lib"
    try:
        rc, log = _run(
            [
                "yosys",
                "-p",
                (
                    f"read_verilog -sv {' '.join(_hdl(req.sources))}; synth -top {req.top}; "
                    f"dfflibmap -liberty {lib}; abc -liberty {lib}; stat -liberty {lib}; "
                    f"write_verilog netlist.v"
                ),
            ],
            wd,
            120,
        )
        area = 0.0
        for line in log.splitlines():
            if "Chip area for module" in line:
                area = float(line.split(":")[-1].strip())
        sdc = wd / "c.sdc"
        sdc.write_text(
            "if {[llength [get_ports -quiet clk]] > 0} {\n"
            f"  create_clock -name clk -period {req.clock_ns} [get_ports clk]\n"
            "}\n"
        )
        sta_tcl = wd / "sta.tcl"
        activity_cmd = f"read_saif {req.activity}" if req.activity else ""
        sta_tcl.write_text(
            f"read_liberty {lib}\nread_verilog netlist.v\nlink_design {req.top}\n"
            f"read_sdc c.sdc\n{activity_cmd}\nreport_checks\nreport_power\n"
        )
        rc2, log2 = _run(["sta", "-exit", "sta.tcl"], wd, 120)
        slacks: list[float] = []
        wns = power = 0.0
        for line in log2.splitlines():
            slack = _reported_slack(line)
            if slack is not None:
                slacks.append(slack)
            if line.strip().startswith("Total") and "Power" not in line:
                total = _last_float(line)
                # sta report_power prints watts; the PPA contract is mW.
                if total is not None:
                    power = total * 1000.0
        if slacks:
            wns = min(slacks)
        ok = bool(rc == 0 and rc2 == 0 and area > 0 and "ERROR:" not in log)
        if ok:
            GATE_PASS.labels(gate="ppa").inc()
        return {
            "ok": ok,
            "area": area,
            "wns_ns": wns,
            "power_mw": power,
            "activity_mode": "saif" if req.activity else "static",
            "log": (log + log2)[-4000:],
        }
    finally:
        shutil.rmtree(wd, ignore_errors=True)
