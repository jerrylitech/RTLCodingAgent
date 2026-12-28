import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer


def expected_grant(req, ptr):
    for off in range(4):
        idx = (ptr + off) % 4
        if (req >> idx) & 1:
            return 1 << idx
    return 0


@cocotb.test()
async def test_round_robin(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.req.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    ptr = 0
    # Exhaustive single-cycle grants across all request patterns and pointer states.
    for cycle in range(64):
        req = (cycle * 5 + 3) % 16
        dut.req.value = req
        await Timer(1, unit="ns")
        exp = expected_grant(req, ptr)
        assert int(dut.gnt.value) == exp, (cycle, req, ptr, int(dut.gnt.value), exp)
        await RisingEdge(dut.clk)
        if exp:
            ptr = ((exp.bit_length() - 1) + 1) % 4

    # Zero requests must produce zero grant.
    dut.req.value = 0
    await Timer(1, unit="ns")
    assert int(dut.gnt.value) == 0
