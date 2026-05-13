`timescale 1ns / 1ps

module tb_bp_calc();

    reg clk;
    reg rst_n;
    reg en;
    reg test_p_bit;

    wire [7:0] bp_result;

    // Instantiate BP Calculation Core
    bp_calc_core u_bp_calc (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .p_bit(test_p_bit),
        .bp_out(bp_result)
    );

    // Clock generation (100MHz)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // Main test sequence
    integer i;
    initial begin
        // Native VCS waveform dumping
        $vcdplusfile("./bp_test.vpd");
        $vcdpluson(0, tb_bp_calc);

        // System Initialization
        rst_n = 0;
        en = 0;
        test_p_bit = 0;

        #20 rst_n = 1;
        
        @(posedge clk);
        en = 1;

        // Phase 1: Feed 8 consecutive '1's
        // We should see k_sel climb from 0 to 8
        // bp_result should follow: 255 -> 220 -> 180 ... -> 5
        for (i = 0; i < 8; i = i + 1) begin
            test_p_bit = 1;
            @(posedge clk);
        end

        // Phase 2: Feed 8 consecutive '0's
        // We should see k_sel drop from 8 back to 0
        // bp_result should follow: 5 -> 20 -> 40 ... -> 255
        for (i = 0; i < 8; i = i + 1) begin
            test_p_bit = 0;
            @(posedge clk);
        end

        // Add some idle cycles at the end
        #50;
        en = 0;
        
        #50 $finish;
    end

endmodule