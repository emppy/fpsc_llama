`timescale 1ns / 1ps

module lfsr_gen #(
    parameter DATA_WIDTH = 8
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  en,
    input  wire [DATA_WIDTH-1:0] threshold,
    output wire                  sc_bit
);

    // 16-bit Galois LFSR state register
    reg [15:0] lfsr_state;

    // Polynomial mask: 0xB400 (Matches Python implementation)
    localparam [15:0] MASK = 16'hB400;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lfsr_state <= 16'hACE1; // Non-zero initial seed
        end else if (en) begin
            // Shift and XOR feedback (Galois LFSR topology)
            if (lfsr_state[0] == 1'b1) begin
                lfsr_state <= (lfsr_state >> 1) ^ MASK;
            end else begin
                lfsr_state <= (lfsr_state >> 1);
            end
        end
    end

    // Extract lower 8 bits for comparison
    wire [DATA_WIDTH-1:0] lfsr_val = lfsr_state[DATA_WIDTH-1:0];

    // Threshold comparison
    assign sc_bit = (threshold > lfsr_val) ? 1'b1 : 1'b0;

endmodule