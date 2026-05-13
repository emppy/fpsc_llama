`timescale 1ns / 1ps

module tb_var_accumulator();

    reg        clk;
    reg        rst_n;
    reg        start;
    reg        i_valid;
    reg  [7:0] i_x;

    wire [7:0] o_var;
    wire       o_done;

    // Instantiate the Variance Accumulator
    var_accumulator #(.CHANNELS(4096)) u_var_acc (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .i_valid(i_valid),
        .i_x(i_x),
        .o_var(o_var),
        .o_done(o_done)
    );

    // Clock generation (100MHz)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // Main Test Sequence
    integer i;
    initial begin
        // Native VCS waveform dumping
        $vcdplusfile("./var_acc_test.vpd");
        $vcdpluson(0, tb_var_accumulator);

        // System Initialization
        rst_n = 0;
        start = 0;
        i_valid = 0;
        i_x = 8'd0;

        #20 rst_n = 1;
        #10;

        // 1. Fire the start pulse
        @(posedge clk);
        start = 1;
        @(posedge clk);
        start = 0;

        $display("----------------------------------------");
        $display("[INFO] Accumulation started for 4096 channels...");
        $display("[INPUT] Sending continuous stream of X = 128 (SC 0.5)");

        // 2. Feed 4096 elements
        for (i = 0; i < 4096; i = i + 1) begin
            i_valid = 1;
            i_x = 8'd128; // Feed SC value of 0.5
            @(posedge clk);
        end

        // Stop feeding data
        i_valid = 0;
        i_x = 8'd0;

        // 3. Wait and observe result
        // Wait for one more cycle for the done signal to assert
        @(posedge clk); 
        
        if (o_done) begin
            $display("[SUCCESS] Accumulation finished!");
            $display("[OUTPUT] Calculated Variance: %d (Expected: 64)", o_var);
            if (o_var == 8'd64) 
                $display("[PASS] The mathematical right-shift is perfectly aligned!");
            else 
                $display("[FAIL] Result mismatch.");
        end else begin
            $display("[ERROR] o_done did not assert in time!");
        end
        $display("----------------------------------------");

        #100 $finish;
    end

endmodule