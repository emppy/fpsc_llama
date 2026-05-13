`timescale 1ns / 1ps

module pwm_scrambler #(
    parameter DATA_WIDTH = 8
)(
    input  wire [DATA_WIDTH-1:0] base_cnt,    // Global counter (0~255) shared across modules
    input  wire [DATA_WIDTH-1:0] hash_offset, // Phase shift from spatial_hash_gen
    input  wire [DATA_WIDTH-1:0] threshold,   // Target value (e.g., bp_out_int8)
    output wire                  sc_bit       // Scrambled PWM output bit
);

    // Phase addition: Automatic overflow acts as modulo 256
    wire [DATA_WIDTH-1:0] scrambled_cnt;
    assign scrambled_cnt = base_cnt + hash_offset;

    // PWM Generation: Output 1 if scrambled counter < threshold
    // Using '<' aligns with Python's '(scaled_counter < threshold_int8)'
    assign sc_bit = (scrambled_cnt < threshold) ? 1'b1 : 1'b0;

endmodule