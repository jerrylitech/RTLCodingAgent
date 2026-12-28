"""Combinational self-contained expansion tasks (checked against reference Python models)."""

from __future__ import annotations

from rtlcodingagent.data.selfcontained_extra import ExtraTask

P = tuple[str, int]


def ports(ins: tuple[P, ...], outs: tuple[P, ...], reg_outs: tuple[str, ...] = (), seq: bool = False) -> str:
    lines: list[str] = []
    if seq:
        lines.extend(["    input wire clk", "    input wire rst"])
    for name, w in ins:
        ws = f" [{w - 1}:0]" if w > 1 else ""
        lines.append(f"    input wire{ws} {name}")
    for name, w in outs:
        ws = f" [{w - 1}:0]" if w > 1 else ""
        kind = "reg" if name in reg_outs else "wire"
        lines.append(f"    output {kind}{ws} {name}")
    return ",\n".join(lines)


def task(
    module: str,
    ins: tuple[P, ...],
    outs: tuple[P, ...],
    decls: str,
    body: str,
    ref_py: str,
    summary: str,
    bullets: list[str],
    reg_outs: tuple[str, ...] = (),
    submodules: str = "",
) -> ExtraTask:
    return ExtraTask(
        module=module,
        kind="comb",
        ins=ins,
        outs=outs,
        header_ports=ports(ins, outs, reg_outs),
        decls=decls,
        body=body,
        ref_py=ref_py,
        summary=summary,
        bullets=tuple(bullets),
        submodules=submodules,
    )


FONT = {
    0: 0x3F, 1: 0x06, 2: 0x5B, 3: 0x4F, 4: 0x66, 5: 0x6D, 6: 0x7D, 7: 0x07,
    8: 0x7F, 9: 0x6F, 10: 0x77, 11: 0x7C, 12: 0x39, 13: 0x5E, 14: 0x79, 15: 0x71,
}
SEG_CASE = "\n".join(f"            4'h{k:x}: seg_t = 7'h{v:02x};" for k, v in FONT.items())
FONT_BULLET = "7-segment table (seg[6:0], bit6=a..bit0=g): " + ", ".join(
    f"{k:x}={v:02x}" for k, v in FONT.items()
)

SUB_CMP = """module mm_cmp_swap8 (
    input wire [7:0] x,
    input wire [7:0] y,
    output wire [7:0] lo,
    output wire [7:0] hi
);
assign lo = (x < y) ? x : y;
assign hi = (x < y) ? y : x;
endmodule"""

SUB_NIB = """module mm_nib_alu (
    input wire [3:0] x,
    input wire [3:0] y,
    input wire [1:0] op,
    output reg [3:0] z,
    output wire c
);
reg [4:0] wide;
always @* begin
    case (op)
        2'd0: wide = {1'b0, x} + {1'b0, y};
        2'd1: wide = {1'b0, x} - {1'b0, y};
        2'd2: wide = {1'b0, (x ^ y)};
        default: wide = {1'b0, (x & y)};
    endcase
end
assign z = wide[3:0];
assign c = wide[4];
endmodule"""


COMB_TASKS: list[ExtraTask] = [
    task(
        "sc_rotl8", (("a", 8), ("sh", 3)), (("y", 8),), "",
        "assign y = (sh == 3'd0) ? a : ((a << sh) | (a >> (4'd8 - {1'b0, sh})));",
        "def ref_step(state, inp):\n"
        "    a, sh = inp\n"
        "    s = sh % 8\n"
        "    y = a if s == 0 else (((a << s) | (a >> (8 - s))) & 0xFF)\n"
        "    return None, (y,)\n",
        "Rotate 8-bit value a left by sh positions (sh in 0..7).",
        ["Rotation wraps bits around the 8-bit word; sh=0 returns a unchanged."],
    ),
    task(
        "sc_rotr8", (("a", 8), ("sh", 3)), (("y", 8),), "",
        "assign y = (sh == 3'd0) ? a : ((a >> sh) | (a << (4'd8 - {1'b0, sh})));",
        "def ref_step(state, inp):\n"
        "    a, sh = inp\n"
        "    s = sh % 8\n"
        "    y = a if s == 0 else (((a >> s) | (a << (8 - s))) & 0xFF)\n"
        "    return None, (y,)\n",
        "Rotate 8-bit value a right by sh positions (sh in 0..7).",
        ["Rotation wraps bits around the 8-bit word; sh=0 returns a unchanged."],
    ),
    task(
        "sc_brev12", (("a", 12),), (("y", 12),), "reg [11:0] t;\ninteger i;",
        "always @* begin\n"
        "    t = 12'd0;\n"
        "    for (i = 0; i < 12; i = i + 1) t[i] = a[11 - i];\n"
        "end\nassign y = t;",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    y = 0\n"
        "    for i in range(12):\n"
        "        if (a >> (11 - i)) & 1:\n"
        "            y |= 1 << i\n"
        "    return None, (y,)\n",
        "Reverse the bit order of the 12-bit input a.",
        ["Output bit i equals input bit 11-i for every i in 0..11."],
    ),
    task(
        "sc_bswap32", (("a", 32), ("mode", 2)), (("y", 32),), "wire [31:0] b0;",
        "assign b0 = mode[0] ? {a[7:0], a[15:8], a[23:16], a[31:24]} : a;\n"
        "assign y = mode[1] ? {b0[15:0], b0[31:16]} : b0;",
        "def ref_step(state, inp):\n"
        "    a, mode = inp\n"
        "    t = a\n"
        "    if mode & 1:\n"
        "        t = ((t & 0xFF) << 24) | ((t & 0xFF00) << 8) | ((t >> 8) & 0xFF00) | ((t >> 24) & 0xFF)\n"
        "    if mode & 2:\n"
        "        t = ((t & 0xFFFF) << 16) | ((t >> 16) & 0xFFFF)\n"
        "    return None, (t,)\n",
        "Configurable 32-bit byte-reversal and 16-bit halfword-swap network.",
        [
            "If mode[0] is 1, reverse the four byte positions (byte 0 becomes byte 3).",
            "Then if mode[1] is 1 on that intermediate result, swap the upper and lower 16-bit halves.",
        ],
    ),
    task(
        "sc_bcd_add", (("a", 8), ("b", 8), ("cin", 1)), (("sum", 8), ("cout", 1)),
        "wire [4:0] lo_sum, hi_sum, lo_adj, hi_adj;\n"
        "wire lo_ge10, hi_ge10;",
        "assign lo_sum = {1'b0, a[3:0]} + {1'b0, b[3:0]} + {4'd0, cin};\n"
        "assign lo_ge10 = (lo_sum >= 5'd10);\n"
        "assign lo_adj = lo_ge10 ? (lo_sum + 5'd6) : lo_sum;\n"
        "assign hi_sum = {1'b0, a[7:4]} + {1'b0, b[7:4]} + {4'd0, lo_ge10};\n"
        "assign hi_ge10 = (hi_sum >= 5'd10);\n"
        "assign hi_adj = hi_ge10 ? (hi_sum + 5'd6) : hi_sum;\n"
        "assign sum = {hi_adj[3:0], lo_adj[3:0]};\n"
        "assign cout = hi_ge10;",
        "def ref_step(state, inp):\n"
        "    a, b, cin = inp\n"
        "    lo_sum = (a & 15) + (b & 15) + cin\n"
        "    lo_ge10 = 1 if lo_sum >= 10 else 0\n"
        "    lo_adj = (lo_sum + 6) & 31 if lo_ge10 else lo_sum\n"
        "    hi_sum = (a >> 4) + (b >> 4) + lo_ge10\n"
        "    hi_ge10 = 1 if hi_sum >= 10 else 0\n"
        "    hi_adj = (hi_sum + 6) & 31 if hi_ge10 else hi_sum\n"
        "    return None, (((hi_adj & 15) << 4) | (lo_adj & 15), hi_ge10)\n",
        "Two-digit packed-BCD adder with decimal adjust (+6 correction per nibble >= 10).",
        [
            "Each 4-bit nibble is summed as a binary integer plus carry from the lower digit.",
            "When a nibble sum is >= 10, add 6 to that sum (5-bit wrap) and emit decimal carry 1.",
            "Low output nibble is sum[3:0], high output nibble is sum[7:4], cout is high-digit decimal carry.",
        ],
    ),
    task(
        "sc_bin2bcd8", (("a", 8),), (("bcd", 12),), "reg [19:0] work;\ninteger i;",
        "always @* begin\n"
        "    work = {12'd0, a};\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (work[19:16] >= 4'd5) work[19:16] = work[19:16] + 4'd3;\n"
        "        if (work[15:12] >= 4'd5) work[15:12] = work[15:12] + 4'd3;\n"
        "        if (work[11:8] >= 4'd5) work[11:8] = work[11:8] + 4'd3;\n"
        "        work = work << 1;\n"
        "    end\n"
        "end\nassign bcd = work[19:8];",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    w = a\n"
        "    for _ in range(8):\n"
        "        for sh in (16, 12, 8):\n"
        "            nib = (w >> sh) & 15\n"
        "            if nib >= 5:\n"
        "                nib = (nib + 3) & 15\n"
        "                w = (w & ~(15 << sh)) | (nib << sh)\n"
        "        w = (w << 1) & 0xFFFFF\n"
        "    return None, (w >> 8,)\n",
        "8-bit binary to 3-digit packed BCD conversion (double-dabble shift algorithm).",
        ["bcd[3:0] holds ones digit, bcd[7:4] tens digit, bcd[11:8] hundreds digit for a in 0..255."],
    ),
    task(
        "sc_gray2bin10", (("g", 10),), (("b", 10),), "reg [9:0] t;\ninteger i;",
        "always @* begin\n"
        "    t[9] = g[9];\n"
        "    for (i = 8; i >= 0; i = i - 1) t[i] = t[i + 1] ^ g[i];\n"
        "end\nassign b = t;",
        "def ref_step(state, inp):\n"
        "    (g,) = inp\n"
        "    out = 0\n"
        "    p = 0\n"
        "    for i in range(9, -1, -1):\n"
        "        p ^= (g >> i) & 1\n"
        "        out |= p << i\n"
        "    return None, (out,)\n",
        "Convert a 10-bit Gray code word g to its binary value b.",
        ["b[i] is the XOR reduction of g[9:i] (MSB is unchanged, each lower bit XORs with prefix)."],
    ),
    task(
        "sc_crc4_byte", (("data", 8), ("crc", 4)), (("crc_out", 4),), "reg [3:0] c;\ninteger i;",
        "always @* begin\n"
        "    c = crc;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (data[7 - i] ^ c[3]) c = (c << 1) ^ 4'h3;\n"
        "        else c = (c << 1);\n"
        "    end\n"
        "end\nassign crc_out = c;",
        "def ref_step(state, inp):\n"
        "    data, c = inp\n"
        "    for i in range(8):\n"
        "        fb = ((data >> (7 - i)) & 1) ^ ((c >> 3) & 1)\n"
        "        c = (((c << 1) & 15) ^ (3 if fb else 0)) & 15\n"
        "    return None, (c,)\n",
        "8-bit message CRC-4 update (polynomial 0x3, non-reflected, MSB-first) starting from crc.",
        [
            "Process data bits from MSB (bit 7) down to LSB (bit 0).",
            "Per bit: feedback = data_bit XOR crc[3]; shift crc left by 1; if feedback is 1 XOR with 4'h3.",
        ],
    ),
    task(
        "sc_crc8_byte", (("data", 8), ("crc", 8)), (("crc_out", 8), ("ok", 1)),
        "reg [7:0] c;\ninteger i;",
        "always @* begin\n"
        "    c = crc;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (data[7 - i] ^ c[7]) c = (c << 1) ^ 8'h07;\n"
        "        else c = (c << 1);\n"
        "    end\n"
        "end\nassign crc_out = c;\nassign ok = (c == 8'h00);",
        "def ref_step(state, inp):\n"
        "    data, c = inp\n"
        "    for i in range(8):\n"
        "        fb = ((data >> (7 - i)) & 1) ^ ((c >> 7) & 1)\n"
        "        c = ((c << 1) & 255) ^ (7 if fb else 0)\n"
        "    return None, (c, 1 if c == 0 else 0)\n",
        "8-bit CRC-8 update with polynomial 0x07 (MSB-first, non-reflected) and zero-residue flag ok.",
        ["feedback = data_msb XOR crc[7]; crc shifts left 1 bit and XORs 8'h07 when feedback is 1."],
    ),
    task(
        "sc_clz_ctz8", (("a", 8),), (("clz", 4), ("ctz", 4), ("nz", 1)),
        "reg [3:0] clz_t, ctz_t;\nreg seen_hi, seen_lo;\ninteger i;",
        "always @* begin\n"
        "    clz_t = 4'd0; seen_hi = 1'b0;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (!seen_hi) begin\n"
        "            if (a[7 - i]) seen_hi = 1'b1;\n"
        "            else clz_t = clz_t + 4'd1;\n"
        "        end\n"
        "    end\n"
        "    ctz_t = 4'd0; seen_lo = 1'b0;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (!seen_lo) begin\n"
        "            if (a[i]) seen_lo = 1'b1;\n"
        "            else ctz_t = ctz_t + 4'd1;\n"
        "        end\n"
        "    end\n"
        "end\nassign clz = clz_t;\nassign ctz = ctz_t;\nassign nz = seen_hi;",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    clz = 0\n"
        "    for i in range(7, -1, -1):\n"
        "        if (a >> i) & 1:\n"
        "            break\n"
        "        clz += 1\n"
        "    ctz = 0\n"
        "    for i in range(8):\n"
        "        if (a >> i) & 1:\n"
        "            break\n"
        "        ctz += 1\n"
        "    return None, (clz, ctz, 1 if a != 0 else 0)\n",
        "Count leading zeros (clz) and trailing zeros (ctz) of 8-bit a, with nonzero flag nz.",
        ["For a=0 both clz and ctz equal 8 and nz is 0."],
    ),
    task(
        "sc_lowmask16", (("x", 16),), (("iso", 16), ("below", 16)),
        "reg [15:0] iso_t, below_t;\nreg found;\ninteger i;",
        "always @* begin\n"
        "    iso_t = 16'd0; below_t = 16'd0; found = 1'b0;\n"
        "    for (i = 0; i < 16; i = i + 1) begin\n"
        "        if (!found && x[i]) begin\n"
        "            iso_t[i] = 1'b1;\n"
        "            found = 1'b1;\n"
        "        end else if (!found) begin\n"
        "            below_t[i] = 1'b1;\n"
        "        end\n"
        "    end\n"
        "end\nassign iso = iso_t;\nassign below = below_t;",
        "def ref_step(state, inp):\n"
        "    (x,) = inp\n"
        "    iso = 0\n"
        "    below = 0\n"
        "    found = False\n"
        "    for i in range(16):\n"
        "        if not found and ((x >> i) & 1):\n"
        "            iso = 1 << i\n"
        "            found = True\n"
        "        elif not found:\n"
        "            below |= 1 << i\n"
        "    return None, (iso, below)\n",
        "Isolate the lowest set bit of x into iso and collect lower-position ones mask into below.",
        ["iso has exactly one bit set (lowest 1 in x), or 0 when x==0.", "below has bits 0..k-1 set when lowest set bit is at index k (0 for k=0 or x==0)."],
    ),
    task(
        "sc_wpop12", (("a", 12),), (("wsum", 5), ("heavy", 1)), "reg [4:0] acc;\ninteger i;",
        "always @* begin\n"
        "    acc = 5'd0;\n"
        "    for (i = 0; i < 12; i = i + 1) begin\n"
        "        if (a[i]) acc = acc + ((i % 3) + 1);\n"
        "    end\n"
        "end\nassign wsum = acc;\nassign heavy = (acc >= 5'd15);",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    s = 0\n"
        "    for i in range(12):\n"
        "        if (a >> i) & 1:\n"
        "            s += (i % 3) + 1\n"
        "    return None, (s, 1 if s >= 15 else 0)\n",
        "Weighted population count of 12-bit a where bit i has weight (i % 3) + 1.",
        ["Bit weights repeat 1, 2, 3 starting at bit 0.", "heavy is 1 when wsum >= 15."],
    ),
    task(
        "sc_med3", (("a", 6), ("b", 6), ("c", 6)), (("hi", 6), ("mid", 6), ("lo", 6)),
        "wire [5:0] ab_lo = (a < b) ? a : b;\n"
        "wire [5:0] ab_hi = (a < b) ? b : a;\n"
        "wire [5:0] bc_hi = (ab_hi < c) ? c : ab_hi;\n"
        "wire [5:0] bc_lo = (ab_hi < c) ? ab_hi : c;\n"
        "wire [5:0] lo_w = (ab_lo < bc_lo) ? ab_lo : bc_lo;\n"
        "wire [5:0] mid_w = (ab_lo < bc_lo) ? bc_lo : ab_lo;",
        "assign hi = bc_hi;\nassign mid = mid_w;\nassign lo = lo_w;",
        "def ref_step(state, inp):\n"
        "    a, b, c = inp\n"
        "    s = sorted([a, b, c])\n"
        "    return None, (s[2], s[1], s[0])\n",
        "Sort three 6-bit inputs and output maximum hi, median mid, and minimum lo.",
        ["Ties are allowed: outputs are always non-increasing hi >= mid >= lo."],
    ),
    task(
        "sc_absdiff8", (("a", 8), ("b", 8), ("mode", 2)), (("y", 8), ("carry", 1), ("lt", 1)),
        "reg [7:0] y_t;\nreg carry_t;\nreg [8:0] w;\nassign lt = (a < b);",
        "always @* begin\n"
        "    w = 9'd0;\n"
        "    case (mode)\n"
        "        2'd0: y_t = (a >= b) ? (a - b) : (b - a);\n"
        "        2'd1: y_t = (a > b) ? (a - b) : 8'd0;\n"
        "        2'd2: begin w = {1'b0, a} + {1'b0, b}; y_t = w[7:0]; end\n"
        "        default: begin w = {1'b0, a} - {1'b0, b}; y_t = w[7:0]; end\n"
        "    endcase\n"
        "    carry_t = (mode == 2'd2) ? w[8] : ((mode == 2'd3) ? ~w[8] : 1'b0);\n"
        "end\nassign y = y_t;\nassign carry = carry_t;",
        "def ref_step(state, inp):\n"
        "    a, b, mode = inp\n"
        "    lt = 1 if a < b else 0\n"
        "    carry = 0\n"
        "    if mode == 0:\n"
        "        y = abs(a - b)\n"
        "    elif mode == 1:\n"
        "        y = (a - b) if a > b else 0\n"
        "    elif mode == 2:\n"
        "        s = a + b\n"
        "        y = s & 255\n"
        "        carry = (s >> 8) & 1\n"
        "    else:\n"
        "        y = (a - b) & 255\n"
        "        carry = 0 if lt else 1\n"
        "    return None, (y, carry, lt)\n",
        "Mode-select 8-bit arithmetic unit: abs diff, saturating sub, wrapping add, wrapping sub.",
        [
            "mode=0 gives |a-b| with carry=0; mode=1 gives max(a-b,0) with carry=0.",
            "mode=2 gives (a+b)&255 with carry=bit8 of sum; mode=3 gives (a-b)&255 with carry=1 iff a>=b.",
        ],
        reg_outs=("y", "carry"),
    ),
    task(
        "sc_alu8", (("a", 8), ("b", 8), ("op", 3)), (("y", 8), ("flag", 1)),
        "reg [7:0] y_t;\nreg flag_t;\nreg [15:0] prod;",
        "always @* begin\n"
        "    y_t = 8'd0;\n"
        "    flag_t = 1'b0;\n"
        "    prod = 16'd0;\n"
        "    case (op)\n"
        "        3'd0: begin {flag_t, y_t} = {1'b0, a} + {1'b0, b}; end\n"
        "        3'd1: begin y_t = a - b; flag_t = (a >= b); end\n"
        "        3'd2: begin y_t = a ^ b; flag_t = ^(a ^ b); end\n"
        "        3'd3: begin y_t = a & b; flag_t = &(a & b); end\n"
        "        3'd4: begin y_t = a | b; flag_t = |(a | b); end\n"
        "        3'd5: begin prod = a * b; y_t = prod[7:0]; flag_t = (prod > 16'd255); end\n"
        "        3'd6: begin y_t = (a > b) ? a : b; flag_t = (a > b); end\n"
        "        default: begin y_t = (a < b) ? a : b; flag_t = (a < b); end\n"
        "    endcase\n"
        "end\nassign y = y_t;\nassign flag = flag_t;",
        "def ref_step(state, inp):\n"
        "    a, b, op = inp\n"
        "    if op == 0:\n"
        "        s = a + b\n"
        "        return None, (s & 255, (s >> 8) & 1)\n"
        "    if op == 1:\n"
        "        return None, ((a - b) & 255, 1 if a >= b else 0)\n"
        "    if op == 2:\n"
        "        y = a ^ b\n"
        "        return None, (y, bin(y).count('1') % 2)\n"
        "    if op == 3:\n"
        "        y = a & b\n"
        "        return None, (y, 1 if y == 255 else 0)\n"
        "    if op == 4:\n"
        "        y = a | b\n"
        "        return None, (y, 1 if y != 0 else 0)\n"
        "    if op == 5:\n"
        "        p = a * b\n"
        "        return None, (p & 255, 1 if p > 255 else 0)\n"
        "    if op == 6:\n"
        "        return None, (max(a, b), 1 if a > b else 0)\n"
        "    return None, (min(a, b), 1 if a < b else 0)\n",
        "8-op 8-bit ALU: 0 add(carry), 1 sub(no-borrow), 2 xor(parity), 3 and(all-ones), 4 or(nonzero), 5 mul-low(overflow), 6 max(gt), 7 min(lt).",
        ["Each op defines its own secondary flag output as described above."],
        reg_outs=("y", "flag"),
    ),
    task(
        "sc_7seg", (("hex", 4),), (("seg", 7), ("is_alpha", 1)), "reg [6:0] seg_t;",
        f"always @* begin\n    case (hex)\n{SEG_CASE}\n    endcase\nend\n"
        "assign seg = seg_t;\nassign is_alpha = (hex >= 4'd10);",
        "FONT = {k: v for k, v in {\n"
        + ", ".join(f"{k}: {v}" for k, v in FONT.items())
        + "\n}.items()}\n"
        "def ref_step(state, inp):\n"
        "    (h,) = inp\n"
        "    return None, (FONT[h], 1 if h >= 10 else 0)\n",
        "Hexadecimal digit (0-F) to active-high 7-segment font decoder with alpha indicator.",
        [FONT_BULLET],
        reg_outs=("seg",),
    ),
    task(
        "sc_lane_pack", (("a", 16), ("sel", 2)), (("nib", 4), ("rep", 16), ("rev", 16)),
        "wire [15:0] sh;",
        "assign sh = a >> {sel, 2'b00};\nassign nib = sh[3:0];\n"
        "assign rep = {nib, nib, nib, nib};\n"
        "assign rev = {a[3:0], a[7:4], a[11:8], a[15:12]};",
        "def ref_step(state, inp):\n"
        "    a, sel = inp\n"
        "    nib = (a >> (sel * 4)) & 15\n"
        "    rep = (nib << 12) | (nib << 8) | (nib << 4) | nib\n"
        "    rev = ((a & 15) << 12) | ((a & 240) << 4) | ((a >> 4) & 240) | (a >> 12)\n"
        "    return None, (nib, rep, rev)\n",
        "Nibble extractor, nibble broadcaster, and nibble-order reverser.",
        ["sel selects nibble 0 (bits 3:0) through 3 (bits 15:12); rev reverses the four nibble positions."],
    ),
    task(
        "sc_hdist12", (("a", 12), ("b", 12)), (("hdist", 4), ("parity", 1)), "reg [3:0] d;\ninteger i;",
        "always @* begin\n"
        "    d = 4'd0;\n"
        "    for (i = 0; i < 12; i = i + 1) begin\n"
        "        if (a[i] ^ b[i]) d = d + 4'd1;\n"
        "    end\n"
        "end\nassign hdist = d;\nassign parity = d[0];",
        "def ref_step(state, inp):\n"
        "    a, b = inp\n"
        "    d = bin(a ^ b).count('1')\n"
        "    return None, (d, d & 1)\n",
        "Hamming distance between 12-bit words a and b (output hdist) plus parity of differing-bit count.",
        ["parity equals 1 when the number of differing bit positions is odd."],
    ),
    task(
        "sc_vote16", (("a", 16), ("k", 5)), (("pass", 1), ("pop", 5), ("short", 5)), "reg [4:0] p;\ninteger i;",
        "always @* begin\n"
        "    p = 5'd0;\n"
        "    for (i = 0; i < 16; i = i + 1) p = p + {4'd0, a[i]};\n"
        "end\nassign pop = p;\nassign pass = (p >= k);\nassign short = (k > p) ? (k - p) : 5'd0;",
        "def ref_step(state, inp):\n"
        "    a, k = inp\n"
        "    p = bin(a).count('1')\n"
        "    return None, (1 if p >= k else 0, p, (k - p) if k > p else 0)\n",
        "Popcount threshold vote: pass when popcount(a) >= k, plus popcount and vote shortfall.",
        ["short is max(k - popcount(a), 0); k is a 5-bit unsigned threshold (0..31)."],
    ),
    task(
        "sc_transpose4x4", (("a", 16),), (("y", 16),), "reg [15:0] t;\ninteger r, c;",
        "always @* begin\n"
        "    t = 16'd0;\n"
        "    for (r = 0; r < 4; r = r + 1)\n"
        "        for (c = 0; c < 4; c = c + 1)\n"
        "            t[r * 4 + c] = a[c * 4 + r];\n"
        "end\nassign y = t;",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    y = 0\n"
        "    for r in range(4):\n"
        "        for c in range(4):\n"
        "            if (a >> (c * 4 + r)) & 1:\n"
        "                y |= 1 << (r * 4 + c)\n"
        "    return None, (y,)\n",
        "4x4 bit-matrix transpose: row-major input bit (c*4+r) moves to output bit (r*4+c).",
        ["Row r of the transposed matrix y[4*r +: 4] is column r of input a."],
    ),
    task(
        "sc_parity32", (("a", 32),), (("even_p", 1), ("odd_p", 1), ("nib_p", 8)),
        "reg [7:0] np;\nwire ep = ^a;\ninteger i;",
        "always @* begin\n"
        "    np = 8'd0;\n"
        "    for (i = 0; i < 8; i = i + 1) np[i] = ^(a[i * 4 +: 4]);\n"
        "end\nassign nib_p = np;\nassign even_p = ep;\nassign odd_p = ~ep;",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    np = 0\n"
        "    for i in range(8):\n"
        "        if bin((a >> (4 * i)) & 15).count('1') % 2:\n"
        "            np |= 1 << i\n"
        "    ep = bin(a).count('1') % 2\n"
        "    return None, (ep, 1 - ep, np)\n",
        "32-bit reduction parity plus per-nibble parity vector.",
        ["even_p is 1 iff total number of 1 bits in a is odd; odd_p is its inverse.", "nib_p[i] is the XOR parity of nibble i (bits 4i..4i+3)."],
    ),
    task(
        "sc_ssat10", (("a", 10), ("b", 10), ("smode", 1)), (("y", 10), ("ovf", 1)),
        "reg signed [10:0] ssum;\nreg [10:0] usum;\nreg [9:0] y_t;\nreg ov_t;",
        "always @* begin\n"
        "    ssum = $signed(a) + $signed(b);\n"
        "    usum = {1'b0, a} + {1'b0, b};\n"
        "    y_t = 10'd0;\n"
        "    ov_t = 1'b0;\n"
        "    if (smode) begin\n"
        "        if (ssum > 11'sd511) begin y_t = 10'd511; ov_t = 1'b1; end\n"
        "        else if (ssum < -11'sd512) begin y_t = 10'h200; ov_t = 1'b1; end\n"
        "        else y_t = ssum[9:0];\n"
        "    end else begin\n"
        "        if (usum > 11'd1023) begin y_t = 10'd1023; ov_t = 1'b1; end\n"
        "        else y_t = usum[9:0];\n"
        "    end\n"
        "end\nassign y = y_t;\nassign ovf = ov_t;",
        "def ref_step(state, inp):\n"
        "    a, b, sm = inp\n"
        "    if sm:\n"
        "        sa = a - 1024 if a >= 512 else a\n"
        "        sb = b - 1024 if b >= 512 else b\n"
        "        s = sa + sb\n"
        "        ov = 1 if (s < -512 or s > 511) else 0\n"
        "        c = max(-512, min(511, s))\n"
        "        return None, (c & 1023, ov)\n"
        "    s = a + b\n"
        "    return None, ((1023 if s > 1023 else s), 1 if s > 1023 else 0)\n",
        "Selectable saturating adder: smode=0 saturates unsigned at 1023; smode=1 saturates signed 10-bit two's complement at [-512, 511].",
        [
            "When smode=1, a and b are interpreted as signed two's complement in -512..511 and output y is the saturated sum in two's complement.",
            "ovf is 1 only when saturation occurs.",
        ],
        reg_outs=("y", "ovf"),
    ),
    task(
        "sc_first_last8", (("a", 8),), (("first", 3), ("last", 3), ("span", 4)),
        "reg [2:0] lo_t, hi_t;\nreg f_lo, f_hi;\nreg [3:0] sp_t;\ninteger i;",
        "always @* begin\n"
        "    lo_t = 3'd0; f_lo = 1'b0;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (!f_lo && a[i]) begin lo_t = i; f_lo = 1'b1; end\n"
        "    end\n"
        "    hi_t = 3'd0; f_hi = 1'b0;\n"
        "    for (i = 7; i >= 0; i = i - 1) begin\n"
        "        if (!f_hi && a[i]) begin hi_t = i; f_hi = 1'b1; end\n"
        "    end\n"
        "    sp_t = f_lo ? ({1'b0, hi_t} - {1'b0, lo_t} + 4'd1) : 4'd0;\n"
        "end\nassign first = lo_t;\nassign last = hi_t;\nassign span = sp_t;",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    idx = [i for i in range(8) if (a >> i) & 1]\n"
        "    if not idx:\n"
        "        return None, (0, 0, 0)\n"
        "    return None, (idx[0], idx[-1], idx[-1] - idx[0] + 1)\n",
        "Find lowest set bit index (first), highest set bit index (last), and inclusive span width.",
        ["For a=0, first=0, last=0, and span=0; for single-bit values span=1."],
    ),
    task(
        "sc_nibble_dist", (("a", 16), ("b", 16)), (("eqmask", 4), ("diffs", 16)),
        "reg [3:0] eq_t;\nreg [15:0] df_t;\nreg [3:0] an, bn;\ninteger i;",
        "always @* begin\n"
        "    eq_t = 4'd0; df_t = 16'd0; an = 4'd0; bn = 4'd0;\n"
        "    for (i = 0; i < 4; i = i + 1) begin\n"
        "        an = a[i * 4 +: 4];\n"
        "        bn = b[i * 4 +: 4];\n"
        "        if (an == bn) eq_t[i] = 1'b1;\n"
        "        df_t[i * 4 +: 4] = (an >= bn) ? (an - bn) : (bn - an);\n"
        "    end\n"
        "end\nassign eqmask = eq_t;\nassign diffs = df_t;",
        "def ref_step(state, inp):\n"
        "    a, b = inp\n"
        "    eq = 0\n"
        "    df = 0\n"
        "    for i in range(4):\n"
        "        an = (a >> (4 * i)) & 15\n"
        "        bn = (b >> (4 * i)) & 15\n"
        "        if an == bn:\n"
        "            eq |= 1 << i\n"
        "        df |= abs(an - bn) << (4 * i)\n"
        "    return None, (eq, df)\n",
        "SIMD per-nibble comparison: equality mask and per-nibble absolute difference.",
        ["Lane i occupies bits 4i+3:4i of a, b, and diffs."],
    ),
    task(
        "sc_wrap_mask8", (("lo", 3), ("hi", 3)), (("mask", 8),), "reg [7:0] m;\ninteger i;",
        "always @* begin\n"
        "    m = 8'd0;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (lo <= hi) begin\n"
        "            if (i >= lo && i <= hi) m[i] = 1'b1;\n"
        "        end else begin\n"
        "            if (i >= lo || i <= hi) m[i] = 1'b1;\n"
        "        end\n"
        "    end\n"
        "end\nassign mask = m;",
        "def ref_step(state, inp):\n"
        "    lo, hi = inp\n"
        "    m = 0\n"
        "    for i in range(8):\n"
        "        on = (lo <= i <= hi) if lo <= hi else (i >= lo or i <= hi)\n"
        "        if on:\n"
        "            m |= 1 << i\n"
        "    return None, (m,)\n",
        "8-bit circular interval bitmask: set bits from lo to hi inclusive, wrapping through bit 0 when lo > hi.",
        ["When lo == hi only that single bit is set; when lo=0, hi=7 all bits are set."],
    ),
    task(
        "sc_crc5", (("data", 8), ("crc", 5)), (("crc_out", 5),), "reg [4:0] c;\ninteger i;",
        "always @* begin\n"
        "    c = crc;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (data[7 - i] ^ c[4]) c = (c << 1) ^ 5'h05;\n"
        "        else c = (c << 1);\n"
        "    end\n"
        "end\nassign crc_out = c;",
        "def ref_step(state, inp):\n"
        "    data, c = inp\n"
        "    for i in range(8):\n"
        "        fb = ((data >> (7 - i)) & 1) ^ ((c >> 4) & 1)\n"
        "        c = ((c << 1) & 31) ^ (5 if fb else 0)\n"
        "    return None, (c,)\n",
        "CRC-5 update with polynomial 0x05 (MSB-first, non-reflected, 5-bit register).",
        ["Process 8 message bits MSB-first; feedback XORs polynomial 5'h05 after left shift when 1."],
    ),
    task(
        "sc_bcd2bin12", (("bcd", 12),), (("bin", 10), ("valid", 1)), "reg [9:0] b;\nwire v = (bcd[11:8] <= 4'd9) && (bcd[7:4] <= 4'd9) && (bcd[3:0] <= 4'd9);",
        "assign b = ({6'd0, bcd[11:8]} * 10'd100) + ({6'd0, bcd[7:4]} * 10'd10) + {6'd0, bcd[3:0]};\nassign bin = b;\nassign valid = v;",
        "def ref_step(state, inp):\n"
        "    (bcd,) = inp\n"
        "    h, t, u = (bcd >> 8) & 15, (bcd >> 4) & 15, bcd & 15\n"
        "    b = (h * 100 + t * 10 + u) & 1023\n"
        "    return None, (b, 1 if (h <= 9 and t <= 9 and u <= 9) else 0)\n",
        "3-digit packed BCD to 10-bit binary decoder with BCD digit validity flag.",
        [
            "bin equals h*100 + t*10 + u (10-bit result).",
            "valid is 1 only when all three nibbles are decimal digits 0..9 (each <= 9).",
        ],
    ),
    task(
        "sc_therm8", (("a", 8),), (("level", 4), ("valid", 1)), "wire [8:0] ap1;\nreg [3:0] cnt;\ninteger i;",
        "assign ap1 = {1'b0, a} + 9'd1;\n"
        "always @* begin\n"
        "    cnt = 4'd0;\n"
        "    for (i = 0; i < 8; i = i + 1) cnt = cnt + {3'd0, a[i]};\n"
        "end\n"
        "assign level = cnt;\nassign valid = (({1'b0, a} & ap1) == 9'd0);",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    cnt = bin(a).count('1')\n"
        "    return None, (cnt, 1 if ((a & (a + 1)) & 0x1FF) == 0 else 0)\n",
        "Low-justified thermometer code decoder: popcount level and validity check.",
        ["Valid thermometer values are 0x00, 0x01, 0x03, ..., 0xFF (k contiguous LSB ones for level=k)."],
    ),
    task(
        "sc_lead_ones8", (("a", 8),), (("lones", 4), ("all1", 1)), "reg [3:0] c;\nreg stop;\ninteger i;",
        "always @* begin\n"
        "    c = 4'd0; stop = 1'b0;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        if (!stop) begin\n"
        "            if (a[7 - i]) c = c + 4'd1;\n"
        "            else stop = 1'b1;\n"
        "        end\n"
        "    end\n"
        "end\nassign lones = c;\nassign all1 = (c == 4'd8);",
        "def ref_step(state, inp):\n"
        "    (a,) = inp\n"
        "    c = 0\n"
        "    for i in range(7, -1, -1):\n"
        "        if (a >> i) & 1:\n"
        "            c += 1\n"
        "        else:\n"
        "            break\n"
        "    return None, (c, 1 if c == 8 else 0)\n",
        "Count contiguous leading ones from the MSB of 8-bit a.",
        ["all1 is 1 only when a is 8'hFF."],
    ),
    task(
        "sc_interleave8", (("a", 8), ("b", 8)), (("y", 16), ("yr", 16)), "reg [15:0] y_t, yr_t;\ninteger i;",
        "always @* begin\n"
        "    y_t = 16'd0; yr_t = 16'd0;\n"
        "    for (i = 0; i < 8; i = i + 1) begin\n"
        "        y_t[2 * i] = a[i];\n"
        "        y_t[2 * i + 1] = b[i];\n"
        "        yr_t[2 * i] = b[7 - i];\n"
        "        yr_t[2 * i + 1] = a[7 - i];\n"
        "    end\n"
        "end\nassign y = y_t;\nassign yr = yr_t;",
        "def ref_step(state, inp):\n"
        "    a, b = inp\n"
        "    y = 0\n"
        "    yr = 0\n"
        "    for i in range(8):\n"
        "        if (a >> i) & 1:\n"
        "            y |= 1 << (2 * i)\n"
        "        if (b >> i) & 1:\n"
        "            y |= 1 << (2 * i + 1)\n"
        "        if (b >> (7 - i)) & 1:\n"
        "            yr |= 1 << (2 * i)\n"
        "        if (a >> (7 - i)) & 1:\n"
        "            yr |= 1 << (2 * i + 1)\n"
        "    return None, (y, yr)\n",
        "Bit interleaving of two bytes: y alternates a[i] (even positions) and b[i] (odd positions).",
        [
            "y has bit 2i = a[i] and bit 2i+1 = b[i].",
            "yr has bit 2i = b[7-i] and bit 2i+1 = a[7-i] (reversed order with swapped roles).",
        ],
    ),
    task(
        "sc_gcd8", (("a", 8), ("b", 8)), (("g", 8),), "reg [7:0] x, y, t;\ninteger i;",
        "always @* begin\n"
        "    x = a; y = b; t = 8'd0;\n"
        "    for (i = 0; i < 12; i = i + 1) begin\n"
        "        if (y != 8'd0) begin\n"
        "            t = x % y;\n"
        "            x = y;\n"
        "            y = t;\n"
        "        end\n"
        "    end\n"
        "end\nassign g = x;",
        "import math\n"
        "def ref_step(state, inp):\n"
        "    a, b = inp\n"
        "    return None, (math.gcd(a, b),)\n",
        "Combinational 8-bit greatest common divisor via unrolled Euclidean modulo iterations.",
        ["g is the greatest common divisor of a and b (gcd(a, 0) = a)."],
    ),
    task(
        "sc_avg4", (("a", 8), ("b", 8), ("c", 8), ("d", 8)), (("avg", 8), ("s10", 10)),
        "wire [9:0] s;\nwire [9:0] sr;",
        "assign s = {2'd0, a} + {2'd0, b} + {2'd0, c} + {2'd0, d};\n"
        "assign sr = s + 10'd3;\nassign avg = sr[9:2];\nassign s10 = s;",
        "def ref_step(state, inp):\n"
        "    a, b, c, d = inp\n"
        "    s = a + b + c + d\n"
        "    return None, ((s + 3) >> 2, s)\n",
        "Four-operand average rounded to nearest with ties up, plus exact 10-bit sum.",
        ["avg = (a + b + c + d + 3) >> 2; s10 is the unrounded sum (0..1020)."],
    ),
    task(
        "sc_xorshift8", (("x0", 8),), (("y1", 8), ("y2", 8)), "reg [7:0] t1, t2;",
        "always @* begin\n"
        "    t1 = x0 ^ (x0 << 3);\n"
        "    t1 = t1 ^ (t1 >> 5);\n"
        "    t1 = t1 ^ (t1 << 1);\n"
        "    t2 = t1 ^ (t1 << 3);\n"
        "    t2 = t2 ^ (t2 >> 5);\n"
        "    t2 = t2 ^ (t2 << 1);\n"
        "end\nassign y1 = t1;\nassign y2 = t2;",
        "def ref_step(state, inp):\n"
        "    (x,) = inp\n"
        "    out = []\n"
        "    for _ in range(2):\n"
        "        x = (x ^ (x << 3)) & 255\n"
        "        x = (x ^ (x >> 5)) & 255\n"
        "        x = (x ^ (x << 1)) & 255\n"
        "        out.append(x)\n"
        "    return None, tuple(out)\n",
        "Two cascaded 8-bit xorshift steps (shifts left 3, right 5, left 1) with 8-bit truncation after every step.",
        [
            "Each xorshift step computes x = (x XOR (x << 3)) truncated to 8 bits, then x XOR (x >> 5), then x XOR (x << 1) truncated to 8 bits.",
            "y1 is after one step from x0; y2 is after applying the same step again to y1.",
        ],
    ),
    task(
        "mm_sort4",
        (("a", 8), ("b", 8), ("c", 8), ("d", 8)),
        (("s0", 8), ("s1", 8), ("s2", 8), ("s3", 8)),
        "wire [7:0] ab_l, ab_h, cd_l, cd_h, ac_l, ac_h, bd_l, bd_h;",
        "mm_cmp_swap8 u0 (.x(a), .y(b), .lo(ab_l), .hi(ab_h));\n"
        "mm_cmp_swap8 u1 (.x(c), .y(d), .lo(cd_l), .hi(cd_h));\n"
        "mm_cmp_swap8 u2 (.x(ab_l), .y(cd_l), .lo(s0), .hi(ac_h));\n"
        "mm_cmp_swap8 u3 (.x(ab_h), .y(cd_h), .lo(bd_l), .hi(s3));\n"
        "mm_cmp_swap8 u4 (.x(ac_h), .y(bd_l), .lo(s1), .hi(s2));",
        "def ref_step(state, inp):\n"
        "    s = sorted(inp)\n"
        "    return None, tuple(s)\n",
        "Four-input sorting network built from five compare-and-swap submodules, outputs ascending s0 <= s1 <= s2 <= s3.",
        ["Top-level instantiates submodule mm_cmp_swap8; hierarchy depth includes submodule logic."],
        submodules=SUB_CMP,
    ),
    task(
        "mm_lane_alu",
        (("a", 8), ("b", 8), ("op", 2)),
        (("z", 8), ("c_hi", 1), ("c_lo", 1)),
        "",
        "mm_nib_alu hi_u (.x(a[7:4]), .y(b[7:4]), .op(op), .z(z[7:4]), .c(c_hi));\n"
        "mm_nib_alu lo_u (.x(a[3:0]), .y(b[3:0]), .op(op), .z(z[3:0]), .c(c_lo));",
        "def _nib(x, y, op):\n"
        "    if op == 0:\n"
        "        w = x + y\n"
        "    elif op == 1:\n"
        "        w = (x - y) & 31\n"
        "    elif op == 2:\n"
        "        w = x ^ y\n"
        "    else:\n"
        "        w = x & y\n"
        "    return w & 15, (w >> 4) & 1\n\n"
        "def ref_step(state, inp):\n"
        "    a, b, op = inp\n"
        "    zh, ch = _nib((a >> 4) & 15, (b >> 4) & 15, op)\n"
        "    zl, cl = _nib(a & 15, b & 15, op)\n"
        "    return None, ((zh << 4) | zl, ch, cl)\n",
        "Two parallel 4-bit nibble ALU submodules sharing op: op 0 add, 1 subtract, 2 xor, 3 and.",
        [
            "For op=0, z nibble is (x+y)&15 and c is carry out ((x+y)>>4)&1.",
            "For op=1, 5-bit subtraction w=(x-y)&31 yields z=w&15 and c=(w>>4)&1.",
        ],
        submodules=SUB_NIB,
    ),
]
