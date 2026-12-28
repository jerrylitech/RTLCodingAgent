"""Sequential and clocked multi-module self-contained expansion tasks."""

from __future__ import annotations

from rtlcodingagent.data.selfcontained_extra import ExtraTask
from rtlcodingagent.data.selfcontained_extra_comb import P, ports


def seq_task(
    module: str,
    ins: tuple[P, ...],
    outs: tuple[P, ...],
    decls: str,
    body: str,
    ref_py: str,
    init_state: object,
    summary: str,
    bullets: list[str],
    reg_outs: tuple[str, ...] = (),
    submodules: str = "",
) -> ExtraTask:
    return ExtraTask(
        module=module,
        kind="seq",
        ins=ins,
        outs=outs,
        header_ports=ports(ins, outs, reg_outs, seq=True),
        decls=decls,
        body=body,
        ref_py=ref_py,
        init_state=init_state,
        summary=summary,
        bullets=tuple(bullets),
        submodules=submodules,
    )


SUB_MUL4 = """module mm_mul4 (
    input wire [3:0] x,
    input wire [3:0] y,
    output wire [7:0] p
);
assign p = x * y;
endmodule"""

SUB_B2G4 = """module mm_bin_to_gray4 (
    input wire [3:0] b,
    output wire [3:0] g
);
assign g = b ^ (b >> 1);
endmodule"""


SEQ_TASKS: list[ExtraTask] = [
    seq_task(
        "sc_mod_acc13", (("d", 4), ("en", 1)), (("q", 4),),
        "reg [3:0] q_reg;\nwire [4:0] s = {1'b0, q_reg} + {1'b0, d};\n"
        "wire [4:0] m1 = (s >= 5'd13) ? (s - 5'd13) : s;\n"
        "wire [4:0] m2 = (m1 >= 5'd13) ? (m1 - 5'd13) : m1;",
        "always @(posedge clk) begin\n"
        "    if (rst) q_reg <= 4'd0;\n"
        "    else if (en) q_reg <= m2[3:0];\n"
        "end\nassign q = q_reg;",
        "def ref_step(state, inp):\n"
        "    q, = state\n"
        "    d, en = inp\n"
        "    nq = (q + d) % 13 if en else q\n"
        "    return (nq,), (nq,)\n",
        (0,),
        "Clocked modulo-13 accumulator (q wraps to (q+d) % 13 when en is high).",
        ["rst synchronously clears q to 0; d is an unsigned 4-bit value 0..15."],
        reg_outs=("q",),
    ),
    seq_task(
        "sc_updown_sat8", (("en", 1), ("up", 1), ("load", 1), ("din", 8)), (("q", 8),),
        "reg [7:0] q_reg;",
        "always @(posedge clk) begin\n"
        "    if (rst) q_reg <= 8'd0;\n"
        "    else if (load) q_reg <= din;\n"
        "    else if (en) begin\n"
        "        if (up) begin if (q_reg != 8'd255) q_reg <= q_reg + 8'd1; end\n"
        "        else begin if (q_reg != 8'd0) q_reg <= q_reg - 8'd1; end\n"
        "    end\n"
        "end\nassign q = q_reg;",
        "def ref_step(state, inp):\n"
        "    q, = state\n"
        "    en, up, load, din = inp\n"
        "    nq = q\n"
        "    if load:\n"
        "        nq = din\n"
        "    elif en:\n"
        "        if up and q != 255:\n"
        "            nq = q + 1\n"
        "        elif (not up) and q != 0:\n"
        "            nq = q - 1\n"
        "    return (nq,), (nq,)\n",
        (0,),
        "8-bit saturating up/down counter with synchronous load.",
        [
            "Priority: rst clears to 0, then load sets q=din, then en counts up (saturating at 255) or down (saturating at 0).",
            "Holding a saturated value at 0 or 255 does not wrap it.",
        ],
        reg_outs=("q",),
    ),
    seq_task(
        "sc_lfsr8", (("en", 1),), (("q", 8), ("fb", 1)), "reg [7:0] q_reg;\nwire fb_w;",
        "assign fb_w = q_reg[7] ^ q_reg[5] ^ q_reg[4] ^ q_reg[3];\n"
        "always @(posedge clk) begin\n"
        "    if (rst) q_reg <= 8'hAC;\n"
        "    else if (en) q_reg <= {q_reg[6:0], fb_w};\n"
        "end\nassign q = q_reg;\nassign fb = fb_w;",
        "def _fb(x):\n"
        "    return ((x >> 7) ^ (x >> 5) ^ (x >> 4) ^ (x >> 3)) & 1\n\n"
        "def ref_step(state, inp):\n"
        "    q, = state\n"
        "    en, = inp\n"
        "    nq = (((q << 1) | _fb(q)) & 0xFF) if en else q\n"
        "    return (nq,), (nq, _fb(nq))\n",
        (0xAC,),
        "8-bit Fibonacci LFSR advancing left by one bit on en, with feedback fb exposed combinationally.",
        [
            "Feedback polynomial taps are q[7] XOR q[5] XOR q[4] XOR q[3]; new bit enters at q[0] via {q[6:0], fb}.",
            "Synchronous rst loads seed 8'hAC; fb output always equals feedback of the current q state.",
        ],
    ),
    seq_task(
        "sc_lfsr16", (("en", 1),), (("q", 16),), "reg [15:0] q_reg;",
        "always @(posedge clk) begin\n"
        "    if (rst) q_reg <= 16'h1ACE;\n"
        "    else if (en) begin\n"
        "        if (q_reg[0]) q_reg <= (q_reg >> 1) ^ 16'h002D;\n"
        "        else q_reg <= (q_reg >> 1);\n"
        "    end\n"
        "end\nassign q = q_reg;",
        "def ref_step(state, inp):\n"
        "    q, = state\n"
        "    en, = inp\n"
        "    if en:\n"
        "        nq = ((q >> 1) ^ 0x002D) if (q & 1) else (q >> 1)\n"
        "    else:\n"
        "        nq = q\n"
        "    return (nq,), (nq,)\n",
        (0x1ACE,),
        "16-bit Galois LFSR shifting right on en with XOR mask 16'h002D when outgoing bit q[0] is 1.",
        ["Synchronous rst loads seed 16'h1ACE; when en=0 state holds."],
    ),
    seq_task(
        "sc_rr_arb4", (("req", 4), ("adv", 1)), (("gnt", 4),), "reg [1:0] ptr;\nreg [3:0] gnt_t;",
        "always @* begin\n"
        "    gnt_t = 4'd0;\n"
        "    case (ptr)\n"
        "        2'd0: begin if (req[0]) gnt_t = 4'b0001; else if (req[1]) gnt_t = 4'b0010; else if (req[2]) gnt_t = 4'b0100; else if (req[3]) gnt_t = 4'b1000; end\n"
        "        2'd1: begin if (req[1]) gnt_t = 4'b0010; else if (req[2]) gnt_t = 4'b0100; else if (req[3]) gnt_t = 4'b1000; else if (req[0]) gnt_t = 4'b0001; end\n"
        "        2'd2: begin if (req[2]) gnt_t = 4'b0100; else if (req[3]) gnt_t = 4'b1000; else if (req[0]) gnt_t = 4'b0001; else if (req[1]) gnt_t = 4'b0010; end\n"
        "        default: begin if (req[3]) gnt_t = 4'b1000; else if (req[0]) gnt_t = 4'b0001; else if (req[1]) gnt_t = 4'b0010; else if (req[2]) gnt_t = 4'b0100; end\n"
        "    endcase\n"
        "end\n"
        "always @(posedge clk) begin\n"
        "    if (rst) ptr <= 2'd0;\n"
        "    else if (adv && gnt_t != 4'd0) begin\n"
        "        case (gnt_t)\n"
        "            4'b0001: ptr <= 2'd1;\n"
        "            4'b0010: ptr <= 2'd2;\n"
        "            4'b0100: ptr <= 2'd3;\n"
        "            default: ptr <= 2'd0;\n"
        "        endcase\n"
        "    end\n"
        "end\nassign gnt = gnt_t;",
        "def _gnt(p, req):\n"
        "    for k in range(4):\n"
        "        b = (p + k) % 4\n"
        "        if (req >> b) & 1:\n"
        "            return 1 << b\n"
        "    return 0\n\n"
        "def ref_step(state, inp):\n"
        "    req, adv = inp\n"
        "    g0 = _gnt(state, req)\n"
        "    ns = state\n"
        "    if adv and g0:\n"
        "        for b in range(4):\n"
        "            if (g0 >> b) & 1:\n"
        "                ns = (b + 1) % 4\n"
        "                break\n"
        "    return ns, (_gnt(ns, req),)\n",
        0,
        "4-channel round-robin arbiter with combinational one-hot grant and round-robin pointer.",
        [
            "Pointer ptr (0..3, reset to 0) is the highest-priority request index; scanning wraps from ptr through ptr+3 modulo 4 to select the first asserted req bit.",
            "When adv=1 and grant is nonzero at a rising edge, ptr advances to (granted_index + 1) % 4; otherwise ptr holds.",
            "gnt output reflects the current ptr and current req combinationally.",
        ],
    ),
    seq_task(
        "sc_token4", (("inc", 1), ("take", 1)), (("q", 3),), "reg [2:0] q_reg;\nwire [2:0] q_inc, q_next;",
        "assign q_inc = (inc && q_reg < 3'd4) ? (q_reg + 3'd1) : q_reg;\n"
        "assign q_next = (take && q_inc > 3'd0) ? (q_inc - 3'd1) : q_inc;\n"
        "always @(posedge clk) begin\n"
        "    if (rst) q_reg <= 3'd0;\n"
        "    else q_reg <= q_next;\n"
        "end\nassign q = q_reg;",
        "def ref_step(state, inp):\n"
        "    q, = state\n"
        "    inc, take = inp\n"
        "    s = q + (1 if inc else 0)\n"
        "    if s > 4:\n"
        "        s = 4\n"
        "    if take and s > 0:\n"
        "        s -= 1\n"
        "    return (s,), (s,)\n",
        (0,),
        "4-credit token bucket: inc adds one credit (capped at 4) before take consumes one credit if available.",
        [
            "Within one clock cycle: first add inc credit saturating at 4, then if take is 1 and remaining credits > 0 subtract 1.",
            "Simultaneous inc and take cancels out when the bucket is non-empty, and still adds 1 credit when starting from empty.",
        ],
    ),
    seq_task(
        "sc_divn", (("period", 4),), (("cnt", 4), ("tick", 1)), "reg [3:0] c_q;\nreg t_q;\nwire wrap = (c_q >= period);",
        "always @(posedge clk) begin\n"
        "    if (rst) begin c_q <= 4'd0; t_q <= 1'b0; end\n"
        "    else if (wrap) begin c_q <= 4'd0; t_q <= 1'b1; end\n"
        "    else begin c_q <= c_q + 4'd1; t_q <= 1'b0; end\n"
        "end\nassign cnt = c_q;\nassign tick = t_q;",
        "def ref_step(state, inp):\n"
        "    c, t = state\n"
        "    period, = inp\n"
        "    if c >= period:\n"
        "        nc, nt = 0, 1\n"
        "    else:\n"
        "        nc, nt = c + 1, 0\n"
        "    return (nc, nt), (nc, nt)\n",
        (0, 0),
        "Programmable clock-enable divider: tick pulses high for one cycle when counter wraps at cnt >= period.",
        ["With rst asserted synchronously cnt and tick clear to 0; wrap comparison uses current period each cycle."],
    ),
    seq_task(
        "sc_edge3", (("sig", 1),), (("rise", 1), ("fall", 1), ("level", 1)), "reg m1, m2, prev;",
        "always @(posedge clk) begin\n"
        "    if (rst) begin m1 <= 1'b0; m2 <= 1'b0; prev <= 1'b0; end\n"
        "    else begin m1 <= sig; m2 <= m1; prev <= m2; end\n"
        "end\nassign rise = m2 & ~prev;\nassign fall = ~m2 & prev;\nassign level = m2;",
        "def ref_step(state, inp):\n"
        "    m1, m2, prev = state\n"
        "    sig, = inp\n"
        "    nm1, nm2, nprev = sig, m1, m2\n"
        "    return (nm1, nm2, nprev), (nm2 & (1 - nprev), (1 - nm2) & nprev, nm2)\n",
        (0, 0, 0),
        "Two-flop input synchronizer plus one-cycle edge detector.",
        [
            "Registers shift m1<=sig, m2<=m1, prev<=m2 on each clock (all reset to 0 by rst).",
            "Combinational outputs from current registers: rise = m2 & ~prev, fall = ~m2 & prev, level = m2.",
        ],
    ),
    seq_task(
        "sc_seq1011", (("b_in", 1),), (("found", 1),), "reg [1:0] st;\nreg f_q;\nreg [1:0] nst;",
        "always @* begin\n"
        "    case (st)\n"
        "        2'd0: nst = b_in ? 2'd1 : 2'd0;\n"
        "        2'd1: nst = b_in ? 2'd1 : 2'd2;\n"
        "        2'd2: nst = b_in ? 2'd3 : 2'd0;\n"
        "        default: nst = b_in ? 2'd1 : 2'd2;\n"
        "    endcase\n"
        "end\n"
        "always @(posedge clk) begin\n"
        "    if (rst) begin st <= 2'd0; f_q <= 1'b0; end\n"
        "    else begin st <= nst; f_q <= (st == 2'd3) && b_in; end\n"
        "end\nassign found = f_q;",
        "def _nst(st, b):\n"
        "    table = {0: (0, 1), 1: (2, 1), 2: (0, 3), 3: (2, 1)}\n"
        "    return table[st][b & 1]\n\n"
        "def ref_step(state, inp):\n"
        "    st, f = state\n"
        "    b, = inp\n"
        "    nf = 1 if (st == 3 and b == 1) else 0\n"
        "    return (_nst(st, b), nf), (nf,)\n",
        (0, 0),
        "Overlapping binary sequence detector for pattern 1011 with registered one-cycle pulse output found.",
        [
            "Internal match-length state st (0..3) advances through prefixes of 1011 and overlaps on suffixes; st and found reset to 0 on rst.",
            "At each rising edge with rst=0, found is registered as 1 iff previous st was 3 (matched 101 prefix) and current input b_in is 1.",
        ],
    ),
    seq_task(
        "sc_pwm4", (("duty", 4),), (("cnt", 4), ("out", 1)), "reg [3:0] c_q;",
        "always @(posedge clk) begin\n"
        "    if (rst) c_q <= 4'd0;\n"
        "    else c_q <= c_q + 4'd1;\n"
        "end\nassign cnt = c_q;\nassign out = (c_q < duty);",
        "def ref_step(state, inp):\n"
        "    c, = state\n"
        "    duty, = inp\n"
        "    nc = (c + 1) & 15\n"
        "    return (nc,), (nc, 1 if nc < duty else 0)\n",
        (0,),
        "4-bit free-running PWM counter (wraps every 16 clocks) with combinational comparison output.",
        ["cnt increments modulo 16 on each clock (rst sets 0); out is 1 iff current cnt < duty."],
    ),
    seq_task(
        "sc_ring7", (("dir", 1),), (("q", 7),), "reg [6:0] q_reg;",
        "always @(posedge clk) begin\n"
        "    if (rst) q_reg <= 7'h01;\n"
        "    else if (dir) q_reg <= {q_reg[5:0], q_reg[6]};\n"
        "    else q_reg <= {q_reg[0], q_reg[6:1]};\n"
        "end\nassign q = q_reg;",
        "def ref_step(state, inp):\n"
        "    q, = state\n"
        "    dir, = inp\n"
        "    nq = ((((q << 1) & 127) | (q >> 6)) if dir else ((q >> 1) | ((q & 1) << 6)))\n"
        "    return (nq,), (nq,)\n",
        (1,),
        "7-bit rotating ring register: rotates left on dir=1, right on dir=0, seeded to 7'h01 on rst.",
        ["Rotation preserves the single 1 bit continuously (wrap-around bit shift, not shift-in-zero)."],
    ),
    seq_task(
        "sc_pkt_len4", (("start", 1), ("len", 4)), (("cnt", 4), ("busy", 1)), "reg [3:0] c_q;\nreg b_q;",
        "always @(posedge clk) begin\n"
        "    if (rst) begin c_q <= 4'd0; b_q <= 1'b0; end\n"
        "    else if (start) begin c_q <= len; b_q <= (len != 4'd0); end\n"
        "    else if (b_q) begin\n"
        "        if (c_q > 4'd1) c_q <= c_q - 4'd1;\n"
        "        else begin c_q <= 4'd0; b_q <= 1'b0; end\n"
        "    end\n"
        "end\nassign cnt = c_q;\nassign busy = b_q;",
        "def ref_step(state, inp):\n"
        "    c, b = state\n"
        "    start, ln = inp\n"
        "    if start:\n"
        "        c, b = ln, 1 if ln != 0 else 0\n"
        "    elif b:\n"
        "        if c > 1:\n"
        "            c = c - 1\n"
        "        else:\n"
        "            c, b = 0, 0\n"
        "    return (c, b), (c, b)\n",
        (0, 0),
        "Packet length countdown timer: start loads len and asserts busy when len != 0; busy counts down to 0 then clears.",
        ["Priority is rst, then start, then active countdown; non-busy cycles without start hold cnt and busy."],
    ),
    seq_task(
        "sc_sigma4", (("din", 4),), (("acc", 4), ("pulse", 1)), "reg [3:0] a_q;\nreg p_q;\nwire [4:0] sum = {1'b0, a_q} + {1'b0, din};",
        "always @(posedge clk) begin\n"
        "    if (rst) begin a_q <= 4'd0; p_q <= 1'b0; end\n"
        "    else begin a_q <= sum[3:0]; p_q <= sum[4]; end\n"
        "end\nassign acc = a_q;\nassign pulse = p_q;",
        "def ref_step(state, inp):\n"
        "    a, p = state\n"
        "    d, = inp\n"
        "    s = a + d\n"
        "    na, np = s & 15, (s >> 4) & 1\n"
        "    return (na, np), (na, np)\n",
        (0, 0),
        "First-order sigma-delta DAC bit accumulator: acc holds 4-bit phase accumulator and pulse holds carry output.",
        ["Both acc and pulse are registered; pulse equals carry-out (bit 4) of (acc + din)."],
    ),
    seq_task(
        "sc_fir3", (("x", 8),), (("y", 10),), "reg [7:0] d1, d2;\nreg [9:0] y_q;\nwire [9:0] acc_w = {2'd0, x} + {1'd0, d1, 1'b0} + {2'd0, d2};",
        "always @(posedge clk) begin\n"
        "    if (rst) begin d1 <= 8'd0; d2 <= 8'd0; y_q <= 10'd0; end\n"
        "    else begin d1 <= x; d2 <= d1; y_q <= acc_w; end\n"
        "end\nassign y = y_q;",
        "def ref_step(state, inp):\n"
        "    d1, d2, y = state\n"
        "    x, = inp\n"
        "    ny = (x + 2 * d1 + d2) & 1023\n"
        "    return (x, d1, ny), (ny,)\n",
        (0, 0, 0),
        "Three-tap symmetric FIR filter with fixed coefficients [1, 2, 1] and registered output y.",
        [
            "Delay taps d1 and d2 shift x on every clock (all state registers reset to 0 by rst).",
            "Registered y updates at the same edge to x_current + 2*d1_previous + d2_previous (i.e. computed from input values before the edge).",
        ],
    ),
    seq_task(
        "mm_acc_mul4", (("x", 4), ("y", 4), ("en", 1)), (("acc", 8),), "reg [7:0] acc_q;\nwire [7:0] prod;",
        "mm_mul4 u_mul (.x(x), .y(y), .p(prod));\n"
        "always @(posedge clk) begin\n"
        "    if (rst) acc_q <= 8'd0;\n"
        "    else if (en) acc_q <= acc_q + prod;\n"
        "end\nassign acc = acc_q;",
        "def ref_step(state, inp):\n"
        "    a, = state\n"
        "    x, y, en = inp\n"
        "    na = (a + x * y) & 255 if en else a\n"
        "    return (na,), (na,)\n",
        (0,),
        "Multiply-accumulate datapath: 4x4 multiplier submodule feeds an 8-bit wrapping accumulator.",
        ["When en=1 acc updates to (acc + x*y) mod 256 at posedge; rst clears acc to 0; en=0 holds acc."],
        reg_outs=("acc",),
        submodules=SUB_MUL4,
    ),
    seq_task(
        "sc_run_len4", (("d", 1),), (("run", 4), ("last", 1)), "reg [3:0] r_q;\nreg l_q;",
        "always @(posedge clk) begin\n"
        "    if (rst) begin r_q <= 4'd0; l_q <= 1'b0; end\n"
        "    else begin\n"
        "        l_q <= d;\n"
        "        if (d == l_q) begin\n"
        "            if (r_q != 4'd15) r_q <= r_q + 4'd1;\n"
        "        end else r_q <= 4'd1;\n"
        "    end\n"
        "end\nassign run = r_q;\nassign last = l_q;",
        "def ref_step(state, inp):\n"
        "    r, l = state\n"
        "    d, = inp\n"
        "    if d == l:\n"
        "        nr = r if r == 15 else r + 1\n"
        "    else:\n"
        "        nr = 1\n"
        "    return (nr, d), (nr, d)\n",
        (0, 0),
        "Saturating run-length counter of consecutive identical input bits (counts starting after reset reference last=0).",
        [
            "rst sets run=0 and last=0; last always updates to current input d on each clock.",
            "If current d equals previous last, run increments unless already 15; otherwise run resets to 1.",
        ],
    ),
    seq_task(
        "sc_bucket_acc", (("sel", 1), ("inc", 1)), (("c0", 6), ("c1", 6)), "reg [5:0] q0, q1;",
        "always @(posedge clk) begin\n"
        "    if (rst) begin q0 <= 6'd0; q1 <= 6'd0; end\n"
        "    else if (inc) begin\n"
        "        if (sel == 1'b0) begin if (q0 != 6'd63) q0 <= q0 + 6'd1; end\n"
        "        else begin if (q1 != 6'd63) q1 <= q1 + 6'd1; end\n"
        "    end\n"
        "end\nassign c0 = q0;\nassign c1 = q1;",
        "def ref_step(state, inp):\n"
        "    c0, c1 = state\n"
        "    sel, inc = inp\n"
        "    if inc:\n"
        "        if sel == 0 and c0 != 63:\n"
        "            c0 += 1\n"
        "        elif sel == 1 and c1 != 63:\n"
        "            c1 += 1\n"
        "    return (c0, c1), (c0, c1)\n",
        (0, 0),
        "Dual-bucket saturating event counter: sel chooses which of two 6-bit counters increments when inc=1.",
        ["Each counter saturates independently at 63 and clears to 0 on rst."],
    ),
    seq_task(
        "sc_barrel16", (("load", 1), ("d", 16), ("sh", 4), ("dir", 1)), (("q", 16),), "reg [15:0] q_reg;\nwire [15:0] lrot, rrot;",
        "assign lrot = (sh == 4'd0) ? q_reg : ((q_reg << sh) | (q_reg >> (5'd16 - {1'b0, sh})));\n"
        "assign rrot = (sh == 4'd0) ? q_reg : ((q_reg >> sh) | (q_reg << (5'd16 - {1'b0, sh})));\n"
        "always @(posedge clk) begin\n"
        "    if (rst) q_reg <= 16'd0;\n"
        "    else if (load) q_reg <= d;\n"
        "    else if (dir) q_reg <= lrot;\n"
        "    else q_reg <= rrot;\n"
        "end\nassign q = q_reg;",
        "def ref_step(state, inp):\n"
        "    q, = state\n"
        "    load, d, sh, dr = inp\n"
        "    s = sh % 16\n"
        "    if load:\n"
        "        nq = d\n"
        "    elif dr:\n"
        "        nq = q if s == 0 else (((q << s) | (q >> (16 - s))) & 65535)\n"
        "    else:\n"
        "        nq = q if s == 0 else (((q >> s) | (q << (16 - s))) & 65535)\n"
        "    return (nq,), (nq,)\n",
        (0,),
        "Clocked 16-bit bidirectional barrel rotator with synchronous load.",
        [
            "Priority: rst clears q, then load loads d, else rotate left (dir=1) or right (dir=0) by sh (0..15) positions.",
            "Rotation wraps 16-bit bits; sh=0 leaves q unchanged.",
        ],
    ),
    seq_task(
        "sc_crc8_serial", (("en", 1), ("b_in", 1)), (("crc", 8),), "reg [7:0] c_q;\nwire fb = b_in ^ c_q[7];",
        "always @(posedge clk) begin\n"
        "    if (rst) c_q <= 8'd0;\n"
        "    else if (en) begin\n"
        "        if (fb) c_q <= (c_q << 1) ^ 8'h07;\n"
        "        else c_q <= (c_q << 1);\n"
        "    end\n"
        "end\nassign crc = c_q;",
        "def ref_step(state, inp):\n"
        "    c, = state\n"
        "    en, b = inp\n"
        "    if en:\n"
        "        fb = b ^ ((c >> 7) & 1)\n"
        "        nc = ((c << 1) & 255) ^ (7 if fb else 0)\n"
        "    else:\n"
        "        nc = c\n"
        "    return (nc,), (nc,)\n",
        (0,),
        "Serial bit-by-bit CRC-8 register (polynomial 0x07, MSB-first) advancing one bit per clock when en=1.",
        ["feedback = input b_in XOR crc[7]; state shifts left by 1 and XORs 8'h07 when feedback is 1; rst clears to 8'h00."],
    ),
    seq_task(
        "mm_gray_wrap", (("en", 1),), (("gray", 4), ("wrap", 1)), "reg [3:0] b_q;\nreg w_q;\nwire [3:0] g_w;",
        "mm_bin_to_gray4 u_g (.b(b_q), .g(g_w));\n"
        "always @(posedge clk) begin\n"
        "    if (rst) begin b_q <= 4'd0; w_q <= 1'b0; end\n"
        "    else begin\n"
        "        w_q <= 1'b0;\n"
        "        if (en) begin\n"
        "            b_q <= b_q + 4'd1;\n"
        "            if (b_q == 4'd15) w_q <= 1'b1;\n"
        "        end\n"
        "    end\n"
        "end\nassign gray = g_w;\nassign wrap = w_q;",
        "def ref_step(state, inp):\n"
        "    b, w = state\n"
        "    en, = inp\n"
        "    nw = 1 if (en and b == 15) else 0\n"
        "    nb = ((b + 1) & 15) if en else b\n"
        "    return (nb, nw), (nb ^ (nb >> 1), nw)\n",
        (0, 0),
        "Binary counter submodule-driven Gray code output with registered wrap pulse on terminal count.",
        [
            "4-bit binary state b increments modulo 16 when en=1 (rst clears b and wrap to 0).",
            "gray output comes from a bin-to-gray submodule (b XOR b>>1 on current b register); wrap is a registered 1-cycle pulse asserted on edges where previous b was 15 and en was 1.",
        ],
        submodules=SUB_B2G4,
    ),
]
