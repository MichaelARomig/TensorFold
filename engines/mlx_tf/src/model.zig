//! Clean-room Qwen3.5 / Qwen3.8 Hybrid GDN + GQA Metal forward engine.
//!
//! Zero Apple MLX. Zero TensorFold code. Supports:
//!   - Fast chunked prefill (1..128 rows)
//!   - Dedicated coalesced 32-col 128-bit qmv_1 for single-token decode (M == 1)
//!   - M5 hardware tensor-unit qk_{16,32,48} for multi-row speculative chain & tree verification (M = 2..128)
//!   - Fast speculative state commit (commitKeep) for both GDN and KV cache
//!   - Optional 5-layer hidden tap capture for DFlash2 drafting
const std = @import("std");
const shaders = @import("shaders");
const mtl = @import("metal4.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const samp_mod = @import("sampler.zig");
const tfq5_mod = @import("tfq5.zig");
const ergo_mod = @import("ergo.zig");
const model_params = @import("model_params.zig");
const model_pipes = @import("model_pipes.zig");
const tree_steps = @import("tree_steps.zig");
pub const compileTreeSteps = tree_steps.compileTreeSteps;
pub const Tfq3Pipes = model_pipes.Tfq3Pipes;
pub const Tfq5Pipes = model_pipes.Tfq5Pipes;
pub const ErgoPipes = model_pipes.ErgoPipes;
pub const EmbedParams = model_params.EmbedParams;
pub const NormParams = model_params.NormParams;
pub const AffineParams = model_params.AffineParams;
pub const Tfq3Dims = model_params.Tfq3Dims;

pub const ModelConfig = cfg_mod.ModelConfig;
pub const ModelWeights = w_mod.ModelWeights;
pub const QkMatrix = w_mod.QkMatrix;
pub const AffineMatrix = w_mod.AffineMatrix;
pub const Bf16Matrix = w_mod.Bf16Matrix;
pub const Tfq3Matrix = w_mod.Tfq3Matrix;
pub const Tfq5Matrix = w_mod.Tfq5Matrix;
const SubLinear = w_mod.SubLinear;
pub const LinearWeight = w_mod.LinearWeight;
pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;
pub const Pipeline = mtl.Pipeline;
const Size = mtl.Size;

extern "c" fn clock_gettime_nsec_np(clock: c_int) u64;
pub fn nowMs() f64 {
    return @as(f64, @floatFromInt(clock_gettime_nsec_np(8))) / 1e6;
}

pub const tap_layers = [5]usize{ 5, 19, 33, 47, 61 };

pub const Pipelines = struct {
    libs: [6]mtl.Library, // qk_universal, norm_ops, attention, mlp_ops, sample, affine_any
    gdn_lib: ?mtl.Library = null,
    mamba_lib: ?mtl.Library = null,
    moe_lib: ?mtl.Library = null,
    qk_m5_lib: ?mtl.Library = null,
    tfq3: ?Tfq3Pipes = null,
    tfq5: ?Tfq5Pipes = null,
    ergo: ?ErgoPipes = null,
    has_tensor_ops: bool = false,
    qk_16: ?Pipeline = null,
    qk_32: ?Pipeline = null,
    qk_48: ?Pipeline = null,
    qk_64: ?Pipeline = null,
    moe_expert_qk16_batched: ?Pipeline = null,
    qmm_simd_8: Pipeline,
    qmm_simd_16: Pipeline,
    qmv_1: Pipeline,
    qmv_1_8col: Pipeline,
    qmv_1_sk2: Pipeline,
    qmv_1_narrow: Pipeline,
    qmv_1_silu_mul: Pipeline,
    qmv_1_silu_mul_sk4: Pipeline,
    qmv_1_argmax: Pipeline,
    qmv_affine_any: Pipeline,
    qmm_affine_any: Pipeline,
    bf16_linear_mv1: Pipeline,
    bf16_linear_mm: Pipeline,
    embed_lookup_any: Pipeline,
    embed_lookup: Pipeline,
    rms_norm_sums: Pipeline,
    add_rms_norm_sums: Pipeline,
    rms_norm_1_sg: Pipeline,
    rms_norm_1_wide: Pipeline,
    scale_bf16: Pipeline,
    norm_res_norm_sums: Pipeline,
    lfm2_short_conv_sums: Pipeline,
    add_bias_bf16: Pipeline,
    splice_vision_embs: Pipeline,
    gdn_norm_gate_sums: Pipeline,
    gdn_conv: ?Pipeline = null,
    gdn_commit_history: ?Pipeline = null,
    gdn_scan_1: ?Pipeline = null,
    gdn_scan_2: ?Pipeline = null,
    gdn_scan_4: ?Pipeline = null,
    gdn_scan_8: ?Pipeline = null,
    gdn_conv_batched: ?Pipeline = null,
    gdn_scan_batched: ?Pipeline = null,
    gdn_fused_step_1: ?Pipeline = null,
    gdn_conv_scan_split_1: ?Pipeline = null,
    gdn_scan_record_corr: ?Pipeline = null,
    gdn_rewind_dual: ?Pipeline = null,
    attn_qk_rope_store: Pipeline,
    attn_qk_rope_store_forked: Pipeline,
    attn_flash_fused: Pipeline,
    attn_flash_forked: Pipeline,
    attn_flash_split: Pipeline,
    attn_merge_gate_sums: Pipeline,
    attn_std128_rope_store: Pipeline,
    attn_std128_flash: Pipeline,
    attn_std128_decode_1: Pipeline,
    attn_qwen35_decode_1: Pipeline,
    attn_std128_prefill: Pipeline,
    attn_gen_rope_store: Pipeline,
    attn_gen_flash: Pipeline,
    mla_rms_norm_sums: Pipeline,
    mla_q_rope: Pipeline,
    mla_kv_a_norm_rope: Pipeline,
    mla_kv_b_scatter: Pipeline,
    mla_flash_attn: Pipeline,
    kv_compact_gather: Pipeline,
    kv_compact_scatter: Pipeline,
    gu_activate_sums: Pipeline,
    geglu_activate_sums: Pipeline,
    logit_softcap: Pipeline,
    argmax_stage1: Pipeline,
    argmax_stage2: Pipeline,
    copy_u4: Pipeline,
    // Nemotron-H Mamba-2 + Sparse MoE + General SwiGLU MoE kernels (compiled on demand)
    mamba2_conv_silu: ?Pipeline = null,
    mamba2_ssm_scan: ?Pipeline = null,
    mamba2_norm_gate_sums: ?Pipeline = null,
    moe_gate_logits: ?Pipeline = null,
    moe_topk_select: ?Pipeline = null,
    relu2_sums: ?Pipeline = null,
    qmv_1_relu2: ?Pipeline = null,
    moe_expert_qmv: ?Pipeline = null,
    moe_combine_shared: ?Pipeline = null,
    moe_bucket_tokens: ?Pipeline = null,
    moe_expert_qmm_batched: ?Pipeline = null,
    moe_gather_x_sums: ?Pipeline = null,
    moe_swiglu_gu_qk4: ?Pipeline = null,
    moe_swiglu_gu_affine: ?Pipeline = null,
    moe_swiglu_dn_affine: ?Pipeline = null,
    moe_swiglu_gu_bf16: ?Pipeline = null,
    moe_swiglu_dn_bf16: ?Pipeline = null,
    moe_shared_gate_scalar: ?Pipeline = null,
    moe_combine_swiglu: ?Pipeline = null,

    pub const compile = @import("model_pipelines.zig").compile;

    pub const deinit = @import("model_pipelines.zig").deinit;
};

pub const Options = struct {
    max_rows: u32 = 128,
    max_context: u32 = 8192,
    gu_parts: u32 = 0, // 0 = auto (4 on >=27B, 1 on smaller models)
    capture_taps: bool = false,
};

pub const PassTiming = struct {
    wall_ms: f64 = 0,
    encode_ms: f64 = 0,
};

pub const GdnVerifyLayout = struct {
    q_off: usize,
    k_off: usize,
    v_off: usize,
    decay_off: usize,
    mix_off: usize,
    qkv_off: usize,
    corr_off: usize,
    layer_stride: usize,
};

pub const Model = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    c: ModelConfig,
    w: ModelWeights,
    p: Pipelines,
    fence: mtl.Fence,
    max_rows: u32,
    max_context: u32,
    sums_stride: u32,
    gu_parts: u32,
    commit_every: usize,
    capture_taps: bool,

    // Scratch buffers
    scratch_bufs: std.ArrayList(Buffer) = .empty,
    tokens_buf: Buffer,
    h_buf: Buffer,
    normed_buf: Buffer,
    sums_buf: Buffer,
    proj_big_buf: Buffer,
    delta_buf: Buffer,
    act_buf: Buffer,
    gdn_scan_out_buf: Buffer,
    conv_windows_buf: Buffer,
    scan_steps_buf: Buffer,
    keep_rows_buf: Buffer,
    attn_q_buf: Buffer,
    inv_freq_buf: Buffer,
    inv_freq_local_buf: Buffer,
    positions_buf: Buffer,
    kv_slots_buf: Buffer,
    seq_lens_buf: Buffer,
    tree_masks_buf: Buffer,
    partial_acc_buf: Buffer,
    partial_ml_buf: Buffer,
    kv_tmp_k_buf: Buffer,
    kv_tmp_v_buf: Buffer,
    logits_buf: Buffer,
    argmax_val_buf: Buffer,
    argmax_idx_buf: Buffer,
    out_tok_buf: Buffer,
    out_val_buf: Buffer,

    // Per-linear-layer verify cache (holds q, k, v, decay, mix, raw qkv for fast commitKeep)
    gdn_verify_buf: Buffer,
    gdn_vl: GdnVerifyLayout,

    // Optional 5-layer hidden taps for DFlash2 drafter ([5][max_rows][hidden] bf16)
    taps_buf: ?Buffer = null,
    taps_layer_stride: usize = 0,
    // Optional TFQ3 FWHT rotation & split-K reduction scratch (allocated only when tfq3_store != null)
    tfq3_xrot_buf: ?Buffer = null,
    tfq3_yr_buf: ?Buffer = null,
    tfq3_yr_elems: usize = 0,

    // Persistent stream state
    gdn_state_buf: Buffer,
    gdn_hist_buf: Buffer,
    gdn_hist_alt_buf: Buffer,
    k_cache_buf: Buffer,
    v_cache_buf: Buffer,
    gdn_state_stride: usize,
    gdn_hist_stride: usize,
    kv_layer_stride: usize,
    // Nemotron-H Mamba-2 & Sparse MoE persistent + scratch buffers
    mamba_state_buf: Buffer,
    mamba_hist_buf: Buffer,
    mamba_hist_alt_buf: Buffer,
    mamba_conv_out_buf: Buffer,
    mamba_ssm_out_buf: Buffer,
    moe_logits_buf: Buffer,
    moe_inds_buf: Buffer,
    moe_weights_buf: Buffer,
    moe_act_buf: Buffer,
    moe_out_buf: Buffer,
    moe_offsets_buf: Buffer,
    moe_counts_buf: Buffer,
    moe_buckets_buf: Buffer,
    moe_x_buf: Buffer,
    moe_sums_buf: Buffer,
    moe_shared_gate_buf: Buffer,
    moe_shared_out_buf: Buffer,
    // MLA scratch buffers (allocated when c.use_mla)
    mla_q_raw_buf: Buffer,
    mla_q_norm_buf: Buffer,
    mla_kv_a_buf: Buffer,
    mla_kv_lat_buf: Buffer,
    mla_kpe_buf: Buffer,
    // LiquidAI LFM2 / LFM2.5 ShortConv history state ([numShortConvLayers][l_cache - 1][hidden] bf16)
    lfm_hist_buf: Buffer,
    lfm_hist_stride: usize,
    // Amazon-FMR/Ergo FP32 residual stream, parallel FP32 expert scratch, and fixed 512+max_rows ring KV cache
    ergo_res_buf: Buffer,
    ergo_expert_f32_buf: Buffer,
    ergo_local_k_buf: Buffer,
    ergo_local_v_buf: Buffer,
    ergo_local_ring_size: u32 = 0,
    ergo_local_kv_stride: usize = 0,
    // Multimodal VLM embedding splice state (active only during prefillWithEmbeddings)
    splice_idx_buf: Buffer,
    splice_embs_ref: ?BufferRef = null,
    mamba_state_stride: usize,
    mamba_hist_stride: usize,
    pos: u32 = 0,
    tape_capture: bool = false,
    auto_api: bool = true,
    last_timing: PassTiming = .{},

    pub const max_splits: u32 = 32;
    pub var use_qmv_1: bool = true;
    pub var use_fused_1: bool = true;
    pub var use_split_k: bool = true;

    pub const init = @import("model_init.zig").init;

    pub fn deinit(self: *Model) void {
        self.freeScratch();
        self.fence.deinit();
        self.p.deinit();
        self.w.deinit();
    }

    pub fn allocScratch(self: *Model, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(len);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    pub fn freeScratch(self: *Model) void {
        for (self.scratch_bufs.items) |b| b.deinit();
        self.scratch_bufs.deinit(self.a);
    }

    pub fn reset(self: *Model) void {
        @memset(self.gdn_state_buf.ptr[0..self.gdn_state_buf.len], 0);
        @memset(self.gdn_hist_buf.ptr[0..self.gdn_hist_buf.len], 0);
        @memset(self.gdn_hist_alt_buf.ptr[0..self.gdn_hist_alt_buf.len], 0);
        if (self.c.arch == .nemotron_h) {
            @memset(self.mamba_state_buf.ptr[0..self.mamba_state_buf.len], 0);
            @memset(self.mamba_hist_buf.ptr[0..self.mamba_hist_buf.len], 0);
            @memset(self.mamba_hist_alt_buf.ptr[0..self.mamba_hist_alt_buf.len], 0);
        }
        if (self.c.is_lfm) {
            @memset(self.lfm_hist_buf.ptr[0..self.lfm_hist_buf.len], 0);
        }
        self.pos = 0;
    }

    /// Prefill prompt tokens in chunks up to `chunk_size` (<= max_rows).
    /// Returns the greedy next token ID predicted from the final prompt position (and populates `logits_buf`).
    pub fn prefill(self: *Model, prompt: []const u32, chunk_size: u32) !u32 {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
        const cap = @min(chunk_size, self.max_rows);
        var offset: usize = 0;
        var next_tok: u32 = 0;
        while (offset < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - offset, cap));
            const is_last = (offset + n == prompt.len);
            next_tok = try self.forwardCommitChain(prompt[offset..][0..n], is_last, is_last);
            offset += n;
        }
        return next_tok;
    }

    pub const prefillWithEmbeddings = @import("model_forward.zig").prefillWithEmbeddings;

    /// Decode one token (committed immediately) using fused LM-head argmax (zero logits_buf write).
    pub fn step(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardCommitChain(&one, true, false);
    }

    /// Decode one token (committed immediately) and materialize full bf16 logits in `logits_buf` (for sampling).
    pub fn stepWithLogits(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardCommitChain(&one, true, true);
    }

    /// Speculatively verify a linear chain `tokens[0..rows]` without committing GDN state or `pos`.
    /// Returns the slice of target greedy picks `picks[0..rows]` (in shared memory, valid until next call).
    pub fn verifyChain(self: *Model, tokens: []const u32) ![]const u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_rows) return error.BatchTooLarge;
        const rows: u32 = @intCast(tokens.len);
        var parents: [128]i32 = undefined;
        for (0..rows) |r| parents[r] = @as(i32, @intCast(r)) - 1;
        return self.verifyTree(tokens, parents[0..rows], false);
    }

    pub const verifyTree = @import("model_verify.zig").verifyTree;

    pub const commitKeep = @import("model_verify.zig").commitKeep;

    pub fn readLogit(self: *const Model, token_id: usize) f32 {
        const raw = self.logits_buf.slice(u16, self.c.vocab_size)[token_id];
        return @bitCast(@as(u32, raw) << 16);
    }

    /// Sample one token from row `row` of `logits_buf` using `params` (greedy fast-path when temp == 0).
    pub fn sampleRow(self: *const Model, row: usize, params: samp_mod.SamplingParams, rng: *samp_mod.Rng) !u32 {
        return self.sampleRowWithPenalties(row, params, rng, null);
    }

    pub fn sampleRowWithPenalties(
        self: *const Model,
        row: usize,
        params: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
        seen_counts: ?*const std.AutoHashMap(u32, u32),
    ) !u32 {
        const greedy = self.out_tok_buf.slice(u32, row + 1)[row];
        const has_pen = seen_counts != null and
            ((params.repetition_penalty != 1.0 and params.repetition_penalty > 0.0) or
                params.frequency_penalty != 0.0 or params.presence_penalty != 0.0);
        if (params.temperature <= 1e-6 and !has_pen) return greedy;
        const max_v = self.out_val_buf.slice(f32, row + 1)[row];
        const all_logits = self.logits_buf.slice(u16, (row + 1) * self.c.vocab_size);
        const row_logits = all_logits[row * self.c.vocab_size ..][0..self.c.vocab_size];
        return samp_mod.sampleLogitsWithPenalties(self.a, row_logits, greedy, max_v, params, rng, seen_counts);
    }

    /// Public projection helper reused by multi-stream batching.
    pub fn dispatchQkPub(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32) void {
        self.dispatchQk(enc, x, w, sums, y, rows, parts);
    }

    /// Universal token embedding dispatch (fast 4-bit g64 path or general 2-8b/BF16/F16/F32 path).
    pub fn dispatchEmbed(self: *const Model, enc: *mtl.Encoder, tokens: BufferRef, out: BufferRef, rows: u32) void {
        if (self.w.embed.isFastQk4()) {
            enc.setPipeline(self.p.embed_lookup);
            enc.setRef(tokens, 0);
            enc.setRef(self.w.embed.codes, 1);
            enc.setRef(self.w.embed.scales, 2);
            enc.setRef(self.w.embed.biases, 3);
            enc.setRef(out, 4);
            enc.setValue(EmbedParams{ .rows = rows, .hidden = @intCast(self.c.hidden_size) }, 5);
            enc.dispatchThreads(.{ .width = self.c.hidden_size / 8, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        enc.setPipeline(self.p.embed_lookup_any);
        enc.setRef(tokens, 0);
        enc.setRef(self.w.embed.codes, 1);
        enc.setRef(self.w.embed.scales, 2);
        enc.setRef(self.w.embed.biases, 3);
        enc.setRef(out, 4);
        enc.setValue(AffineParams{
            .rows = rows,
            .N = @intCast(self.c.vocab_size),
            .K = @intCast(self.c.hidden_size),
            .ldx = @intCast(self.c.hidden_size),
            .ldo = @intCast(self.c.hidden_size),
            .bits = self.w.embed.bits,
            .gs = self.w.embed.gs,
            .sb_dtype = @backingInt(self.w.embed.sb_dtype),
            .add_res = 0,
        }, 5);
        enc.dispatchGroups(.{ .width = (self.c.hidden_size + 31) / 32, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    }

    /// Return a host-readable bf16 slice for captured tap `tap_idx` (0..4) at row `row`.
    pub fn tapRowBf16(self: *const Model, tap_idx: usize, row: usize) []const u16 {
        const tb = self.taps_buf orelse unreachable;
        const off = tap_idx * self.taps_layer_stride + row * self.c.hidden_size * 2;
        const ptr: [*]const u16 = @ptrCast(@alignCast(tb.ptr + off));
        return ptr[0..self.c.hidden_size];
    }

    pub fn dispatchQk(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32) void {
        self.dispatchQkOpt(enc, x, w, sums, y, rows, parts, false);
    }

    pub const dispatchAffine = @import("model_dispatch.zig").dispatchAffine;

    pub const dispatchBf16 = @import("model_dispatch.zig").dispatchBf16;

    pub fn dispatchTfq3FwhtX(self: *const Model, enc: *mtl.Encoder, x: BufferRef, k: u32, ldx: u32, rows: u32) void {
        const tp = self.p.tfq3.?;
        const xrot = self.tfq3_xrot_buf.?;
        const dims = Tfq3Dims{
            .rows = rows,
            .n = 0,
            .k = k,
            .ldx = ldx,
            .ldo = 0,
            .sr_split = 0,
            .ksplit = 1,
            .add_res = 0,
        };
        enc.setPipeline(tp.fwht_x);
        enc.setRef(x, 0);
        enc.setBuffer(xrot, 0, 1);
        enc.setValue(dims, 2);
        enc.dispatchGroups(.{ .width = k / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
    }

    pub const dispatchTfq3Rotated = @import("model_dispatch.zig").dispatchTfq3Rotated;

    pub fn dispatchTfq3(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Tfq3Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        self.dispatchTfq3FwhtX(enc, x, m.k, ldx, rows);
        _ = self.dispatchTfq3Rotated(enc, m, y, ldo, rows, add_residual);
    }

    pub const dispatchTfq5 = @import("model_dispatch.zig").dispatchTfq5;

    pub const dispatchQkOpt = @import("model_dispatch.zig").dispatchQkOpt;

    pub const dispatchQk4Opt = @import("model_dispatch.zig").dispatchQk4Opt;

    pub fn dispatchRmsNorm1(self: *const Model, enc: *mtl.Encoder, x: BufferRef, weight: BufferRef, out: BufferRef) void {
        const use_sg = (self.c.hidden_size <= 1024);
        enc.setPipeline(if (use_sg) self.p.rms_norm_1_sg else self.p.rms_norm_1_wide);
        enc.setRef(x, 0);
        enc.setRef(weight, 1);
        enc.setRef(out, 2);
        enc.setValue(NormParams{
            .rows = 1,
            .hidden = @intCast(self.c.hidden_size),
            .sums_stride = 0,
            .eps = self.c.rms_eps,
        }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = if (use_sg) 32 else 128, .height = 1, .depth = 1 });
    }

    pub const forwardCommitChain = @import("model_forward.zig").forwardCommitChain;

    pub const executeForward = @import("model_forward.zig").executeForward;

    pub const layerGdn = @import("model_layer_gdn.zig").layerGdn;

    pub const layerShortConv = @import("model_layer_gdn.zig").layerShortConv;

    pub const layerMla = @import("model_layer_attn.zig").layerMla;

    pub const layerAttention = @import("model_layer_attn.zig").layerAttention;

    pub const postAttention = @import("model_layer_mlp.zig").postAttention;

    pub const mlpMoe = @import("model_layer_mlp.zig").mlpMoe;

    pub const mlpDense = @import("model_layer_mlp.zig").mlpDense;

    pub const postMlp = @import("model_layer_mlp.zig").postMlp;

    pub const executeErgo = @import("model_ergo_forward.zig").executeErgo;

    pub const executeNemotronH = @import("model_nemotron.zig").executeNemotronH;
};

/// executeForward's per-forward values and the layer counters its loop carries, for the per-layer helpers.
pub const Fwd = struct {
    c: *const ModelConfig,
    gdn_qkv_dim: u32,
    gdn_val_dim: u32,
    gdn_all_stride: u32,
    attn_qkv_stride: u32,
    use_fused_gdn_1: bool,
    use_qmv_fused_1: bool,
    use_res_fusion: bool,
    norm_sums_stride: u32,
    hist_src0: u32,
    hist_src1: u32,
    hist_src2: u32,
    scan_pso: ?Pipeline,
    cur_max_seq: u32,
    rows: u32,
    want_logits: bool,
    commit_immediately: bool,
    all_row_logits: bool,
    is_tree: bool,
    scan_slots: u32,
    lin_idx: usize = 0,
    full_idx: usize = 0,
    lfm_conv_idx: usize = 0,
    tap_cursor: usize = 0,
};

pub fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}
