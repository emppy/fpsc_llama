`timescale 1ns / 1ps

module spatial_hash_gen #(
    parameter DATA_WIDTH = 8
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  next_channel, // Pulse to advance to next hidden_dim
    input  wire                  next_layer,   // Pulse to advance to next layer
    output reg  [DATA_WIDTH-1:0] hash_offset   // Generated phase shift offset
);

    // Hardware Magic: 
    // 1009 % 256 = 241
    // 997 % 256 = 229
    localparam [DATA_WIDTH-1:0] CH_STEP = 8'd241;
    localparam [DATA_WIDTH-1:0] LY_STEP = 8'd229;

    reg [DATA_WIDTH-1:0] layer_base;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            layer_base  <= 8'd0;
            hash_offset <= 8'd0;
        end else if (next_layer) begin
            // Update base for new layer and reset channel hash
            layer_base  <= layer_base + LY_STEP;
            hash_offset <= layer_base + LY_STEP;
        end else if (next_channel) begin
            // Increment hash for the next channel
            hash_offset <= hash_offset + CH_STEP;
        end
    end

endmodule