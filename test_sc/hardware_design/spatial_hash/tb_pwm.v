`timescale 1ns / 1ps

module tb_pwm();

    reg clk;
    reg rst_n;
    
    reg [7:0] global_cnt;
    reg [7:0] test_threshold;
    
    // Hash generator controls
    reg next_ch;
    reg next_ly;
    wire [7:0] current_hash;

    wire pwm_out;

    // 1. Instantiate Hash Generator
    spatial_hash_gen #(.DATA_WIDTH(8)) u_hash_gen (
        .clk(clk),
        .rst_n(rst_n),
        .next_channel(next_ch),
        .next_layer(next_ly),
        .hash_offset(current_hash)
    );

    // 2. Instantiate PWM Scrambler
    pwm_scrambler #(.DATA_WIDTH(8)) u_pwm (
        .base_cnt(global_cnt),
        .hash_offset(current_hash),
        .threshold(test_threshold),
        .sc_bit(pwm_out)
    );

    // Clock generation
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // Global counter generation (Simulating seq_len = 256)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) 
            global_cnt <= 8'd0;
        else 
            global_cnt <= global_cnt + 1'b1;
    end

    // Test sequence
    initial begin
        $vcdplusfile("./pwm_test.vpd");
        $vcdpluson(0, tb_pwm);

        // Initialize
        rst_n = 0;
        next_ch = 0;
        next_ly = 0;
        test_threshold = 8'd128; // 50% Duty Cycle

        #20 rst_n = 1;

        // Channel 0 (Default Hash)
        #2560; // Run for one full 8-bit period (256 * 10ns)

        // Advance to Channel 1 (Hash shifted by 241)
        @(posedge clk);
        next_ch = 1;
        @(posedge clk);
        next_ch = 0;
        #2560;

        // Advance to Channel 2
        @(posedge clk);
        next_ch = 1;
        @(posedge clk);
        next_ch = 0;
        #2560;

        $finish;
    end

endmodule