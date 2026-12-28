"""Deterministic self-contained RTL expansion tasks with reference-model cocotb TBs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

COMB_TB = '''import itertools
import random

import cocotb
from cocotb.triggers import Timer

@@REF_PY@@

INPUT_NAMES = @@IN_NAMES@@
INPUT_LIMITS = @@IN_LIMITS@@
OUTPUT_NAMES = @@OUT_NAMES@@
EXHAUSTIVE = @@EXHAUSTIVE@@
SEED = @@SEED@@


def vectors():
    n = len(INPUT_NAMES)
    if EXHAUSTIVE:
        yield from itertools.product(*(range(lim + 1) for lim in INPUT_LIMITS))
        return
    yield tuple(0 for _ in range(n))
    yield tuple(INPUT_LIMITS)
    yield tuple(lim // 2 for lim in INPUT_LIMITS)
    for i, lim in enumerate(INPUT_LIMITS):
        for b in range(lim.bit_length()):
            vec = [0] * n
            vec[i] = 1 << b
            yield tuple(vec)
            vec2 = list(INPUT_LIMITS)
            vec2[i] = lim - (1 << b) if lim >= (1 << b) else 0
            yield tuple(vec2)
    rng = random.Random(SEED)
    for _ in range(600):
        yield tuple(rng.randint(0, lim) for lim in INPUT_LIMITS)


@cocotb.test()
async def test_reference_match(dut):
    count = 0
    for vals in vectors():
        for name, val in zip(INPUT_NAMES, vals):
            getattr(dut, name).value = val
        await Timer(2, unit="ns")
        _, exp = ref_step(None, vals)
        for name, want in zip(OUTPUT_NAMES, exp):
            got = int(getattr(dut, name).value)
            assert got == want, f"vals={vals}: {name}={got}, expected {want}"
        count += 1
    assert count > 0
'''

SEQ_TB = '''import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

@@REF_PY@@

INPUT_NAMES = @@IN_NAMES@@
INPUT_LIMITS = @@IN_LIMITS@@
OUTPUT_NAMES = @@OUT_NAMES@@
STATE0 = @@STATE0@@
SEED = @@SEED@@


def vectors():
    n = len(INPUT_NAMES)
    for _ in range(24):
        yield tuple(0 for _ in range(n))
    for _ in range(24):
        yield tuple(INPUT_LIMITS)
    for i, lim in enumerate(INPUT_LIMITS):
        for b in range(lim.bit_length()):
            vec = [0] * n
            vec[i] = 1 << b
            yield tuple(vec)
    rng = random.Random(SEED)
    for _ in range(300):
        yield tuple(rng.randint(0, lim) for lim in INPUT_LIMITS)


@cocotb.test()
async def test_reference_match(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name in INPUT_NAMES:
        getattr(dut, name).value = 0
    dut.rst.value = 1
    for _ in range(4):
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
    dut.rst.value = 0
    state = STATE0
    for vals in vectors():
        for name, val in zip(INPUT_NAMES, vals):
            getattr(dut, name).value = val
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        state, exp = ref_step(state, vals)
        for name, want in zip(OUTPUT_NAMES, exp):
            got = int(getattr(dut, name).value)
            assert got == want, f"state={state} vals={vals}: {name}={got}, expected {want}"
'''


@dataclass(frozen=True)
class ExtraTask:
    module: str
    kind: str  # "comb" or "seq"
    ins: tuple[tuple[str, int], ...]
    outs: tuple[tuple[str, int], ...]
    header_ports: str
    decls: str
    body: str
    ref_py: str
    summary: str
    bullets: tuple[str, ...]
    init_state: Any = 0
    submodules: str = ""

    def rtl(self) -> str:
        return f"module {self.module} (\n{self.header_ports}\n);\n\n{self.decls}\n\n{self.body}\nendmodule\n"

    def full_rtl(self) -> str:
        top = self.rtl()
        return f"{self.submodules}\n\n{top}" if self.submodules else top

    def spec(self) -> str:
        lines = [f"Top-level module: {self.module}", "", "Ports:"]
        if self.kind == "seq":
            lines.append("- clk: input, width 1 (rising-edge clock)")
            lines.append("- rst: input, width 1 (synchronous active-high reset)")
        for name, w in self.ins:
            bits = f" (bits [{w - 1}:0])" if w > 1 else ""
            lines.append(f"- {name}: input, width {w}{bits}")
        for name, w in self.outs:
            bits = f" (bits [{w - 1}:0])" if w > 1 else ""
            lines.append(f"- {name}: output, width {w}{bits}")
        lines.extend(["", "Behavior:", f"- {self.summary}"])
        lines.extend(f"- {b}" for b in self.bullets)
        return "\n".join(lines) + "\n"

    def tb(self) -> str:
        in_names = repr([n for n, _ in self.ins])
        in_limits = repr([(1 << w) - 1 for _, w in self.ins])
        out_names = repr([n for n, _ in self.outs])
        if self.kind == "comb":
            exhaustive = 1
            for _, w in self.ins:
                exhaustive *= 1 << w
            return (
                COMB_TB.replace("@@REF_PY@@", self.ref_py)
                .replace("@@IN_NAMES@@", in_names)
                .replace("@@IN_LIMITS@@", in_limits)
                .replace("@@OUT_NAMES@@", out_names)
                .replace("@@EXHAUSTIVE@@", "True" if exhaustive <= 512 else "False")
                .replace("@@SEED@@", str(sum(ord(c) for c in self.module)))
            )
        return (
            SEQ_TB.replace("@@REF_PY@@", self.ref_py)
            .replace("@@IN_NAMES@@", in_names)
            .replace("@@IN_LIMITS@@", in_limits)
            .replace("@@OUT_NAMES@@", out_names)
            .replace("@@STATE0@@", repr(self.init_state))
            .replace("@@SEED@@", str(sum(ord(c) for c in self.module)))
        )


def all_extra_tasks() -> list[ExtraTask]:
    from rtlcodingagent.data.selfcontained_extra_comb import COMB_TASKS
    from rtlcodingagent.data.selfcontained_extra_seq import SEQ_TASKS

    tasks = [*COMB_TASKS, *SEQ_TASKS]
    names = [t.module for t in tasks]
    assert len(names) == len(set(names)), "duplicate module names"
    return tasks


def build_extra_records(start_id: int = 17) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, t in enumerate(all_extra_tasks()):
        tid = f"sc-{start_id + idx:02d}"
        records.append(
            {
                "id": tid,
                "module": t.module,
                "rtl": t.full_rtl(),
                "spec": t.spec(),
                "tb": t.tb(),
                "tb_kind": "cocotb",
                "spec_status": "selfcontained-template",
                "source": "smoke-selfcontained",
                "split_group": f"smoke-selfcontained:{t.module}",
                "repo": "https://github.com/jerrylitech/RTLCodingAgent",
                "commit": "local",
                "path": f"data/smoke/selfcontained/raw_extra_{idx}.jsonl",
                "license": "MIT",
                "license_file": "LICENSE",
            }
        )
    return records

