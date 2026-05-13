`timescale 1ns / 1ps

module sobol_gen #(
    parameter DATA_WIDTH = 8
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  en,         // Sequence advance enable
    input  wire [DATA_WIDTH-1:0] threshold,  // 8-bit fixed-point input (0~255)
    output wire                  sc_bit      // Generated stochastic bitstream
);

    // Internal sequence counter
    reg [DATA_WIDTH-1:0] cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cnt <= 8'd0;
        end else if (en) begin
            cnt <= cnt + 1'b1;
        end
    end

    // 1. Counter to Gray Code: G(i) = i ^ (i >> 1)
    wire [DATA_WIDTH-1:0] gray_val;
    assign gray_val = cnt ^ (cnt >> 1);

    // 2. Bit-reversed Gray Code 
    // (Hardware equivalent to Python's dir_vec_rom accumulation with CTZ)
    wire [DATA_WIDTH-1:0] sobol_val;
    assign sobol_val = {gray_val[0], gray_val[1], gray_val[2], gray_val[3], 
                        gray_val[4], gray_val[5], gray_val[6], gray_val[7]};

    // 3. Comparator for SC bitstream generation
    // Output 1 if threshold > sequence value
    assign sc_bit = (threshold > sobol_val) ? 1'b1 : 1'b0;

endmodule