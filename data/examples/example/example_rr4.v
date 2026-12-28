module example_rr4 (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [3:0] req,
    output reg  [3:0] gnt
);
    reg [1:0] ptr;
    reg [1:0] sel;
    integer off;
    reg found;

    always @* begin
        gnt = 4'b0000;
        sel = 2'd0;
        found = 1'b0;
        for (off = 0; off < 4; off = off + 1) begin
            sel = ptr + off[1:0];
            if (!found && req[sel]) begin
                gnt[sel] = 1'b1;
                found = 1'b1;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ptr <= 2'd0;
        end else if (gnt != 4'b0000) begin
            case (gnt)
                4'b0001: ptr <= 2'd1;
                4'b0010: ptr <= 2'd2;
                4'b0100: ptr <= 2'd3;
                default: ptr <= 2'd0;
            endcase
        end
    end
endmodule
