`timescale 1ns / 1ps

module var_accumulator #(
    parameter CHANNELS = 4096 // Number of hidden dimension elements
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,     // Pulse to reset and start accumulation
    input  wire        i_valid,   // High when input feature X is valid
    input  wire [7:0]  i_x,       // Incoming INT8 feature from MAC array

    output reg  [7:0]  o_var,     // Final 8-bit scaled variance
    output reg         o_done     // Pulse when calculation completes
);

    // ==========================================
    // 0. Internal Registers
    // ==========================================
    reg [31:0] sum_sq;           // 32-bit accumulator for squares
    reg [12:0] elem_cnt;         // Counter up to 4096 (needs 13 bits to hold 4096)
    reg        busy;             // Active state flag

    // ==========================================
    // 1. Pipeline: 8-bit x 8-bit = 16-bit Square
    // ==========================================
    // In actual ASIC, this might be pipelined over 1-2 cycles if clock is high.
    // For simplicity, we use combinational logic here.
    wire [15:0] x_squared;
    assign x_squared = i_x * i_x;

    // ==========================================
    // 2. Accumulation & Control FSM
    // ==========================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sum_sq   <= 32'd0;
            elem_cnt <= 13'd0;
            busy     <= 1'b0;
            o_done   <= 1'b0;
            o_var    <= 8'd0;
        end else begin
            // Default pulldown for pulse signal
            o_done <= 1'b0;

            if (start) begin
                // Reset state for a new layer/token
                sum_sq   <= 32'd0;
                elem_cnt <= 13'd0;
                busy     <= 1'b1;
            end 
            else if (busy && i_valid) begin
                // Accumulate the square
                sum_sq   <= sum_sq + x_squared;
                elem_cnt <= elem_cnt + 1'b1;

                // Check if we reached the end of the channel
                if (elem_cnt == CHANNELS - 1) begin
                    busy   <= 1'b0;
                    o_done <= 1'b1;
                    
                    // The Magic Right Shift: >> 20
                    // This perfectly scales sum(X^2) back to an 8-bit SC probability!
                    // We also add a saturation clamp just in case of edge anomalies.
                    if ((sum_sq + x_squared) >= 32'h0FF00000) begin
                        o_var <= 8'hFF; // Saturate to 255
                    end else begin
                        // Shift right by 20 is equivalent to sum_sq[27:20]
                        o_var <= (sum_sq + x_squared) >> 20; 
                    end
                end
            end
        end
    end

endmodule