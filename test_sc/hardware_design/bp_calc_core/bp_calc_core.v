`timescale 1ns / 1ps

module bp_calc_core #(
    // Parameters for Bernstein Polynomial Coefficients (INT8)
    // These are mock values for testing. 
    // In real usage, replace them with your scaled Python fitting results.
    parameter [7:0] C0 = 8'd255, 
    parameter [7:0] C1 = 8'd220,
    parameter [7:0] C2 = 8'd180,
    parameter [7:0] C3 = 8'd140,
    parameter [7:0] C4 = 8'd100,
    parameter [7:0] C5 = 8'd70,
    parameter [7:0] C6 = 8'd40,
    parameter [7:0] C7 = 8'd20,
    parameter [7:0] C8 = 8'd5
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       en,          // Enable signal
    input  wire       p_bit,       // 1-bit Stochastic bitstream input
    output reg  [7:0] bp_out       // Evaluated 8-bit INT8 output coefficient
);

    // 1. Shift Register for Delay Line (8 taps for BP_DEGREE = 8)
    reg [7:0] tap_regs;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tap_regs <= 8'd0;
        end else if (en) begin
            // Shift left, new bit enters at LSB (tap_regs[0])
            tap_regs <= {tap_regs[6:0], p_bit};
        end
    end

    // 2. Adder Tree (Popcount)
    // Count the number of '1's in the 8 taps. Range will be 0 to 8.
    wire [3:0] k_sel;
    
    // In actual ASIC synthesis, this simple '+' tree will be optimized 
    // into a highly efficient Wallace tree or cascade of full/half adders.
    assign k_sel = tap_regs[0] + tap_regs[1] + tap_regs[2] + tap_regs[3] + 
                   tap_regs[4] + tap_regs[5] + tap_regs[6] + tap_regs[7];

    // 3. Look-Up Table (LUT / ROM) for Coefficients
    // Map the sum (k_sel) to the pre-fitted BP coefficient.
    always @(*) begin
        case (k_sel)
            4'd0: bp_out = C0;
            4'd1: bp_out = C1;
            4'd2: bp_out = C2;
            4'd3: bp_out = C3;
            4'd4: bp_out = C4;
            4'd5: bp_out = C5;
            4'd6: bp_out = C6;
            4'd7: bp_out = C7;
            4'd8: bp_out = C8;
            default: bp_out = 8'd0; // Defensive programming for safety
        endcase
    end

endmodule