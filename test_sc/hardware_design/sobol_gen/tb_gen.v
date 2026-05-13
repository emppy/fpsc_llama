`timescale 1ns / 1ps

module tb_gen();

    reg clk;
    reg rst_n;
    reg en;
    reg [7:0] test_threshold;

    wire sobol_bit;
    wire lfsr_bit;

    // Instantiate Sobol Generator
    sobol_gen #(.DATA_WIDTH(8)) u_sobol (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .threshold(test_threshold),
        .sc_bit(sobol_bit)
    );

    // Instantiate LFSR Generator
    lfsr_gen #(.DATA_WIDTH(8)) u_lfsr (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .threshold(test_threshold),
        .sc_bit(lfsr_bit)
    );

    // Counters for probability verification
    integer sobol_ones_count;
    integer lfsr_ones_count;
    integer i;

    // Clock generation (100MHz)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // Main test sequence
    initial begin
        // Native VCS waveform dumping
        $vcdplusfile("./gen_test.vpd");
        $vcdpluson(0, tb_gen);

        // Initialization
        rst_n = 0;
        en = 0;
        test_threshold = 8'd64; // Expected probability: 64/256 = 25%
        sobol_ones_count = 0;
        lfsr_ones_count = 0;

        #20 rst_n = 1;
        
        // Start sequence generation
        @(posedge clk);
        en = 1;

        // Run strictly for 256 cycles (2^8) to observe full period behavior
        for (i = 0; i < 65536; i = i + 1) begin
            @(posedge clk);
            #1; // Small delay for stable sampling in waveform
            if (sobol_bit) sobol_ones_count = sobol_ones_count + 1;
            if (lfsr_bit)  lfsr_ones_count  = lfsr_ones_count  + 1;
        end

        en = 0;

        // Print verification results
        $display("========================================");
        $display("Input Threshold: %d", test_threshold);
        $display("Total Cycles: 256");
        $display("Sobol Gen 1s Count: %d (Math exact: %s)", sobol_ones_count, (sobol_ones_count == test_threshold) ? "YES" : "NO");
        $display("LFSR  Gen 1s Count: %d", lfsr_ones_count);
        $display("========================================");

        #100 $finish;
    end

endmodule