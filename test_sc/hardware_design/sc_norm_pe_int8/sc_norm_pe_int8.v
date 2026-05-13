`timescale 1ns / 1ps

module sc_norm_pe_int8 #(
    parameter CYCLE_LEN = 256 // SC sequence length (8-bit precision)
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,         // Handshake: Start computation pulse
    
    // --- Data Input Interface (Pure INT8) ---
    input  wire [7:0] i_x,           // Input feature X (INT8)
    input  wire [7:0] i_var,         // Variance V of current layer (INT8, pre-calculated)
    input  wire [7:0] i_hash_offset, // Phase scrambling offset (from Top-Level)

    // --- Data Output Interface (Pure INT8) ---
    output reg  [7:0] o_y,           // Normalized output Y (INT8)
    output reg        o_done         // Handshake: Computation complete pulse
);

    // ==========================================
    // 0. Internal Register Declarations
    // ==========================================
    reg [7:0] accum_result;          // Accumulator for SC multiplication
    reg [7:0] cycle_cnt;             // Counter for 256 cycles
    reg       busy;                  // FSM busy flag

    // ==========================================
    // 1. Global Finite State Machine (FSM)
    // ==========================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cycle_cnt <= 8'd0;
            busy      <= 1'b0;
            o_done    <= 1'b0;
            o_y       <= 8'd0;
        end else begin
            o_done <= 1'b0; // Default pull-down
            if (start) begin
                busy      <= 1'b1;
                cycle_cnt <= 8'd0;
            end else if (busy) begin
                if (cycle_cnt == CYCLE_LEN - 1) begin
                    busy   <= 1'b0;         // Stop after 256 cycles
                    o_done <= 1'b1;         // Assert done signal
                    o_y    <= accum_result; // Output final accumulated INT8 result
                end else begin
                    cycle_cnt <= cycle_cnt + 1'b1;
                end
            end
        end
    end

    // ==========================================
    // 2. Variance to Inverse-Sqrt Datapath
    // ==========================================
    wire var_sc_bit;
    
    // 2.1 Convert Variance to Sobol Sequence
    sobol_gen u_sobol_var (
        .clk(clk), 
        .rst_n(rst_n), 
        .en(busy),
        .threshold(i_var), 
        .sc_bit(var_sc_bit)
    );

    wire [7:0] bp_coeff;
    
    // 2.2 Feed into BP Core to fit 1/sqrt(V)
    bp_calc_core u_bp_core (
        .clk(clk), 
        .rst_n(rst_n), 
        .en(busy),
        .p_bit(var_sc_bit), 
        .bp_out(bp_coeff)     // Real-time 8-bit coefficient output
    );

    // ==========================================
    // 3. Feature Multiplication & Scrambling
    // ==========================================
    wire x_sc_bit;
    
    // 3.1 Convert Feature X to Sobol Sequence
    sobol_gen u_sobol_x (
        .clk(clk), 
        .rst_n(rst_n), 
        .en(busy),
        .threshold(i_x), 
        .sc_bit(x_sc_bit)
    );

    wire bp_scrambled_bit;
    
    // 3.2 Convert BP Coeff to Scrambled PWM Waveform
    pwm_scrambler u_pwm (
        .base_cnt(cycle_cnt),
        .hash_offset(i_hash_offset),
        .threshold(bp_coeff),
        .sc_bit(bp_scrambled_bit)
    );

    // 3.3 SC Domain Multiplication (Logical AND)
    wire mult_bit = x_sc_bit & bp_scrambled_bit;

    // ==========================================
    // 4. Result Accumulator (SC back to INT8)
    // ==========================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            accum_result <= 8'd0;
        end else if (start) begin
            accum_result <= 8'd0; // Clear accumulator on start
        end else if (busy) begin
            accum_result <= accum_result + mult_bit; // Accumulate '1's
        end
    end

endmodule