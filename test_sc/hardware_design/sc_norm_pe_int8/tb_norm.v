`timescale 1ns / 1ps

module tb_sc_norm_pe_int8();

    reg        clk;
    reg        rst_n;
    reg        start;
    
    reg  [7:0] test_x;
    reg  [7:0] test_var;
    reg  [7:0] test_hash_offset;

    wire [7:0] result_y;
    wire       done;

    // Instantiate the Processing Element
    sc_norm_pe_int8 #(.CYCLE_LEN(256)) u_pe (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .i_x(test_x),
        .i_var(test_var),
        .i_hash_offset(test_hash_offset),
        .o_y(result_y),
        .o_done(done)
    );

    // Clock generation (100MHz)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // Main Test Sequence
    initial begin
        // Native VCS waveform dumping
        $vcdplusfile("./pe_test.vpd");
        $vcdpluson(0, tb_sc_norm_pe_int8);

        // System Initialization
        rst_n = 0;
        start = 0;
        
        // Define test vectors
        test_x           = 8'd128; // Example X input
        test_var         = 8'd64;  // Example Variance input
        test_hash_offset = 8'd241; // Simulated Phase Shift

        #20 rst_n = 1;
        #10;

        // Fire the start pulse
        @(posedge clk);
        start = 1;
        @(posedge clk);
        start = 0;

        $display("----------------------------------------");
        $display("[INFO] Computation started...");
        $display("[INPUT] X: %d, Var: %d, Hash Offset: %d", test_x, test_var, test_hash_offset);
        
        // Wait for the PE to complete its 256-cycle operation
        wait (done == 1'b1);
        
        // Add a small delay to align with the clock edge for printing
        #1; 
        
        $display("[SUCCESS] Computation finished!");
        $display("[OUTPUT] Normalized Y (INT8): %d", result_y);
        $display("----------------------------------------");

        // Allow some idle cycles before finishing
        #100 $finish;
    end

endmodule