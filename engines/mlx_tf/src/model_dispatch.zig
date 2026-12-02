//! Linear dispatch by weight format: affine, BF16, rotated TFQ3, TFQ5 and the QK paths.
const std = @import("std");
const model = @import("model.zig");
const model_params = @import("model_params.zig");
const mtl = @import("metal4.zig");
const AffineMatrix = model.AffineMatrix;
const AffineParams = model.AffineParams;
const Bf16Matrix = model.Bf16Matrix;
const BufferRef = model.BufferRef;
const LinearWeight = model.LinearWeight;
const Model = model.Model;
const Pipeline = model.Pipeline;
const QkMatrix = model.QkMatrix;
const QkParams = model_params.QkParams;
const Tfq3Dims = model.Tfq3Dims;
const Tfq3Matrix = model.Tfq3Matrix;
const Tfq5Matrix = model.Tfq5Matrix;
const Tfq5Params = model_params.Tfq5Params;

pub fn dispatchAffine(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: AffineMatrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
    const params = AffineParams{
        .rows = rows,
        .N = m.n,
        .K = m.k,
        .ldx = ldx,
        .ldo = ldo,
        .bits = m.bits,
        .gs = m.gs,
        .sb_dtype = @backingInt(m.sb_dtype),
        .add_res = if (add_residual) 1 else 0,
    };
    if (rows == 1) {
        enc.setPipeline(self.p.qmv_affine_any);
        enc.setRef(x, 0);
        enc.setRef(m.codes, 1);
        enc.setRef(m.scales, 2);
        enc.setRef(m.biases, 3);
        enc.setRef(y, 4);
        enc.setValue(params, 5);
        enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    } else {
        enc.setPipeline(self.p.qmm_affine_any);
        enc.setRef(x, 0);
        enc.setRef(m.codes, 1);
        enc.setRef(m.scales, 2);
        enc.setRef(m.biases, 3);
        enc.setRef(y, 4);
        enc.setValue(params, 5);
        enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
}

pub fn dispatchBf16(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Bf16Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
    const params = AffineParams{
        .rows = rows,
        .N = m.n,
        .K = m.k,
        .ldx = ldx,
        .ldo = ldo,
        .bits = 0,
        .gs = 0,
        .sb_dtype = 0,
        .add_res = if (add_residual) 1 else 0,
    };
    if (rows == 1) {
        enc.setPipeline(self.p.bf16_linear_mv1);
        enc.setRef(x, 0);
        enc.setRef(m.ref, 1);
        enc.setRef(y, 2);
        enc.setValue(params, 3);
        enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    } else {
        enc.setPipeline(self.p.bf16_linear_mm);
        enc.setRef(x, 0);
        enc.setRef(m.ref, 1);
        enc.setRef(y, 2);
        enc.setValue(params, 3);
        enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
}

pub fn dispatchTfq3Rotated(self: *const Model, enc: *mtl.Encoder, m: Tfq3Matrix, y: BufferRef, ldo: u32, rows: u32, add_residual: bool) bool {
    const tp = self.p.tfq3.?;
    const xrot = self.tfq3_xrot_buf.?;
    const bi: usize = m.bits - 3;
    const add_r: u32 = if (add_residual) 1 else 0;

    if (rows <= 4) {
        const n_bc = m.k / 128;
        const yr_need: usize = 8 * @as(usize, rows) * @as(usize, m.n);
        const use_2dsk8 = (n_bc >= 8 and m.n <= 8192 and m.k >= 2048 and yr_need <= self.tfq3_yr_elems);
        if (use_2dsk8) {
            const yr = self.tfq3_yr_buf.?;
            const dims = Tfq3Dims{
                .rows = rows,
                .n = m.n,
                .k = m.k,
                .ldx = m.k,
                .ldo = ldo,
                .sr_split = m.sr_split,
                .ksplit = 8,
                .add_res = add_r,
            };
            const pso = if (rows == 1) tp.dec_2dsk8_1[bi] else if (rows == 2) tp.dec_2dsk8_2[bi] else tp.dec_2dsk8_4[bi];
            enc.setPipeline(pso);
            enc.setRef(m.words, 0);
            enc.setRef(m.scales, 1);
            enc.setRef(m.tables, 2);
            enc.setBuffer(xrot, 0, 3);
            enc.setBuffer(yr, 0, 4);
            enc.setValue(dims, 5);
            enc.dispatchGroups(.{ .width = m.n / 32, .height = 8, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(tp.fwht_y);
            enc.setBuffer(yr, 0, 0);
            enc.setRef(y, 1);
            enc.setValue(dims, 2);
            enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            return true;
        } else {
            const dims = Tfq3Dims{
                .rows = rows,
                .n = m.n,
                .k = m.k,
                .ldx = m.k,
                .ldo = ldo,
                .sr_split = m.sr_split,
                .ksplit = 1,
                .add_res = add_r,
            };
            const pso = if (rows == 1) tp.dec_fused1[bi] else if (rows == 2) tp.dec_fused2[bi] else tp.dec_fused4[bi];
            enc.setPipeline(pso);
            enc.setRef(m.words, 0);
            enc.setRef(m.scales, 1);
            enc.setRef(m.tables, 2);
            enc.setBuffer(xrot, 0, 3);
            enc.setRef(y, 4);
            enc.setValue(dims, 5);
            enc.dispatchGroups(.{ .width = m.n / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            return false;
        }
    } else {
        const dims = Tfq3Dims{
            .rows = rows,
            .n = m.n,
            .k = m.k,
            .ldx = m.k,
            .ldo = ldo,
            .sr_split = m.sr_split,
            .ksplit = 1,
            .add_res = add_r,
        };
        enc.setPipeline(tp.prefill[bi]);
        enc.setRef(m.words, 0);
        enc.setRef(m.scales, 1);
        enc.setRef(m.tables, 2);
        enc.setBuffer(xrot, 0, 3);
        enc.setRef(y, 4);
        enc.setValue(dims, 5);
        enc.dispatchGroups(.{ .width = (rows + 15) / 16, .height = m.n / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        return false;
    }
}

pub fn dispatchTfq5(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Tfq5Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
    const tp = self.p.tfq5.?;
    const dummy = self.w.tfq5_store.?.dummyRef();
    const params = Tfq5Params{
        .rows = rows,
        .n = m.n,
        .k = m.k,
        .orig_n = m.orig_n,
        .orig_k = m.orig_k,
        .ldx = ldx,
        .ldo = ldo,
        .rate_x2 = m.rate_x2,
        .has_su = if (m.hasSu()) 1 else 0,
        .has_sv = if (m.hasSv()) 1 else 0,
        .is_mixed = if (m.isMixed()) 1 else 0,
        .add_res = if (add_residual) 1 else 0,
        .ksplit = 1,
        .row_off = 0,
        .k_off = 0,
    };
    if (rows == 1) {
        enc.setPipeline(tp.gemv_bf16);
    } else {
        enc.setPipeline(tp.gemm_bf16);
    }
    enc.setRef(m.words, 0);
    enc.setRef(m.scales, 1);
    enc.setRef(m.su orelse dummy, 2);
    enc.setRef(m.sv orelse dummy, 3);
    enc.setRef(m.lut_fp16, 4);
    enc.setRef(m.rb_rates orelse dummy, 5);
    enc.setRef(m.rb_woffs orelse dummy, 6);
    enc.setRef(x, 7);
    enc.setRef(y, 8);
    enc.setValue(params, 9);
    if (rows == 1) {
        enc.dispatchGroups(.{ .width = m.n / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    } else {
        enc.dispatchGroups(.{ .width = m.n / 128, .height = (rows + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
}

pub fn dispatchQkOpt(self: *const Model, enc: *mtl.Encoder, x: BufferRef, lw: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32, add_residual: bool) void {
    switch (lw) {
        .qk4 => |w| self.dispatchQk4Opt(enc, x, w, sums, y, rows, parts, add_residual),
        .affine => |m| self.dispatchAffine(enc, x, m, y, m.k, m.n, rows, add_residual),
        .bf16 => |m| self.dispatchBf16(enc, x, m, y, m.k, m.n, rows, add_residual),
        .tfq3 => |m| self.dispatchTfq3(enc, x, m, y, m.k, m.n, rows, add_residual),
        .tfq5 => |m| self.dispatchTfq5(enc, x, m, y, m.orig_k, m.orig_n, rows, add_residual),
        .concat => |cat| {
            var has_tfq3 = false;
            for (0..cat.count) |i| {
                if (cat.parts[i] == .tfq3) {
                    has_tfq3 = true;
                    break;
                }
            }
            if (has_tfq3) self.dispatchTfq3FwhtX(enc, x, cat.k, cat.k, rows);
            for (0..cat.count) |i| {
                const y_sub = y.at(@as(usize, cat.col_offs[i]) * 2);
                switch (cat.parts[i]) {
                    .affine => |m| self.dispatchAffine(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                    .bf16 => |m| self.dispatchBf16(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                    .tfq3 => |m| {
                        const used_yr = self.dispatchTfq3Rotated(enc, m, y_sub, cat.n, rows, add_residual);
                        if (used_yr and i + 1 < cat.count) enc.barrier();
                    },
                    .tfq5 => |m| self.dispatchTfq5(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                }
            }
        },
    }
}

pub fn dispatchQk4Opt(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, sums: BufferRef, y: BufferRef, rows: u32, parts: u32, add_residual: bool) void {
    if (rows == 1 and Model.use_qmv_1) {
        const tiles = w.tiles();
        const g_cnt = w.groups();
        const params = QkParams{
            .M = 1,
            .K = @intCast(w.k),
            .N = @intCast(w.n),
            .G = @intCast(g_cnt),
            .first_row = 0,
            .sums_stride = @intCast(self.sums_stride),
            .tile_first = if (add_residual) 1 else 0,
        };
        // 100% contiguous 32-col 128-bit uint4 streaming with empirically optimal K-splitting:
        //   - Wide projections (>=1024 tiles or >=256 tiles & G>=32: lm_head, 2B/27B/30B in_proj): SK=1 zero-barrier
        //   - Narrow projections (<=64 tiles, G>=32: 0.8B/1.5B/2B out_proj/o_proj/down_proj): SK=8 (256..512 SGs!)
        //   - All other projections (0.8B in_proj_all G=16, 1.5B qkv/o, 7B/27B): SK=4 (192..1028 SGs!)
        const is_sk1 = (tiles >= 1024) or (tiles >= 256 and g_cnt >= 32);
        const is_sk8 = (tiles <= 64 and g_cnt >= 32);
        const pso: Pipeline = if (is_sk1)
            self.p.qmv_1
        else if (is_sk8)
            self.p.qmv_1_8col
        else
            self.p.qmv_1_narrow;
        const threads: usize = if (is_sk1) 32 else if (is_sk8) 256 else 128;
        enc.setPipeline(pso);
        enc.setRef(x, 0);
        enc.setRef(w.ref, 1);
        enc.setRef(y, 2);
        enc.setValue(params, 3);
        enc.dispatchGroups(.{ .width = tiles, .height = 1, .depth = 1 }, .{ .width = threads, .height = 1, .depth = 1 });
        return;
    }
    const total_tiles = w.tiles();
    const n_parts = @max(1, parts);

    if (self.p.has_tensor_ops) {
        // 2D L2-cached dispatch: grp.x = m_tile (inner), grp.y = n_tile (outer).
        // All M-tiles for each 32-col weight tile launch simultaneously and share the same weights in L2/SLC!
        const pso: Pipeline = if (rows <= 16)
            self.p.qk_16.?
        else if (rows <= 32)
            self.p.qk_32.?
        else if (rows <= 48)
            self.p.qk_48.?
        else
            self.p.qk_32.?;
        const m_tiles: u32 = if (rows <= 48) 1 else (rows + 31) / 32;
        enc.setPipeline(pso);
        enc.setRef(x, 0);
        enc.setRef(w.ref, 1);
        enc.setRef(sums, 2);
        enc.setRef(y, 3);

        var part: u32 = 0;
        while (part < n_parts) : (part += 1) {
            const t0 = total_tiles * part / n_parts;
            const t1 = total_tiles * (part + 1) / n_parts;
            if (t1 <= t0) continue;
            const params = QkParams{
                .M = @intCast(rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = 0,
                .sums_stride = @intCast(self.sums_stride),
                .tile_first = t0,
            };
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = m_tiles, .height = t1 - t0, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        return;
    }

    var first_row: u32 = 0;
    while (first_row < rows) {
        const rem = rows - first_row;
        const step_rows: u32 = @min(rem, 16);
        const pso: Pipeline = if (step_rows <= 8) self.p.qmm_simd_8 else self.p.qmm_simd_16;
        enc.setPipeline(pso);
        enc.setRef(x, 0);
        enc.setRef(w.ref, 1);
        enc.setRef(sums, 2);
        enc.setRef(y, 3);

        var part: u32 = 0;
        while (part < n_parts) : (part += 1) {
            const t0 = total_tiles * part / n_parts;
            const t1 = total_tiles * (part + 1) / n_parts;
            if (t1 <= t0) continue;
            const params = QkParams{
                .M = @intCast(step_rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = @intCast(first_row),
                .sums_stride = @intCast(self.sums_stride),
                .tile_first = t0,
            };
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = t1 - t0, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        first_row += step_rows;
    }
}
