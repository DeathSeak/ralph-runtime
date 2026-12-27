//! Linear-kernel benchmark on `.ralph` model files.
//!
//! Covers:
//! - Physical-core pinning via `runtime::build_pinned_pool` (avoids HT sibling contention)
//! - Outer-loop decode timing (separates QPC breakdown behind `--profile`)
//! - Linear-kernel pass including `FWHT(Q)` before `o_proj` AND separate FFN `FWHT(H)+LUT`
//! - 4-distinct-token `T_blk=4` prefill benchmark on both `W_gate` (`H=1024`) and `W_down` (`I=4096`)
//! - Read-byte DRAM bandwidth accounting + `std::hint::black_box` + `sink.is_finite()`
//! - Thermal controls: `--fast-open`, `--soak-secs N`, `--max-tok-s F`, `--cooldown-ms N`

use std::env;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ralph_engine::format::{
    Q2Arm10SparseRowView, Q2Arm10View, Q2Arm7M8View, RalphFile, RalphOpenOptions, VerifyMode,
};
use ralph_engine::kernels::{
    select_backend, Arm10Grid, Arm7Grid, KernelBackend, KernelWorkspace, LutBuf,
};
use ralph_engine::runtime::{build_pinned_pool, physical_core_count, ThermalController};

struct LayerViews<'a> {
    qkog: Q2Arm10View<'a>,
    v: Q2Arm7M8View<'a>,
    o: Q2Arm10View<'a>,
    gate: Q2Arm10View<'a>,
    up: Q2Arm10SparseRowView<'a>,
    down: Q2Arm10View<'a>,
    mlp_subln: Vec<f32>,
}

struct BenchOpts {
    path: PathBuf,
    decode_iters: usize,
    fast_open: bool,
    profile: bool,
    soak_secs: f64,
    max_tok_s: Option<f64>,
    cooldown_ms: u64,
}

fn parse_args() -> BenchOpts {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: bench_m1 <model.ralph> [decode_iters] [--fast-open] [--profile] \
             [--soak-secs N] [--max-tok-s F] [--cooldown-ms N]"
        );
        std::process::exit(2);
    }
    let path = PathBuf::from(&args[1]);
    let mut decode_iters: usize = 5;
    let mut fast_open = false;
    let mut profile = false;
    let mut soak_secs = 0.0f64;
    let mut max_tok_s: Option<f64> = None;
    let mut cooldown_ms: u64 = 0;

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--fast-open" => fast_open = true,
            "--profile" => profile = true,
            "--soak-secs" => {
                i += 1;
                soak_secs = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            "--max-tok-s" => {
                i += 1;
                max_tok_s = args.get(i).and_then(|s| s.parse().ok());
            }
            "--cooldown-ms" => {
                i += 1;
                cooldown_ms = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            other => {
                if let Ok(v) = other.parse::<usize>() {
                    decode_iters = v;
                } else {
                    eprintln!("Unknown argument: {other}");
                    std::process::exit(2);
                }
            }
        }
        i += 1;
    }
    if decode_iters == 0 {
        eprintln!("Error: decode_iters must be >= 1");
        std::process::exit(2);
    }
    BenchOpts {
        path,
        decode_iters,
        fast_open,
        profile,
        soak_secs,
        max_tok_s,
        cooldown_ms,
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_with_threads(
    rf: &RalphFile,
    layers: &[LayerViews<'_>],
    backend: &dyn KernelBackend,
    rad_h: Option<&[f32]>,
    rad_q: Option<&[f32]>,
    rad_i: Option<&[f32]>,
    threads: usize,
    opts: &BenchOpts,
) {
    let pool = build_pinned_pool(threads).expect("failed to build pinned rayon thread pool");
    let meta = &rf.metadata;
    let h = meta.hidden_size;
    let i_dim = meta.intermediate_size;
    let q_dim = meta.num_attention_heads * meta.head_dim;
    let kv_dim = meta.num_key_value_heads * meta.head_dim;
    let qkog_dim = layers[0].qkog.out_dim;
    let lm_head = rf.get_q8_0("embed_tokens").expect("embed_tokens missing");

    let x_h: Vec<f32> = (0..h).map(|j| ((j as f32 * 0.137).sin()) * 0.5).collect();
    let x_ffn_in: Vec<f32> = (0..h).map(|j| ((j as f32 * 0.211).cos()) * 0.5).collect();
    let x_q: Vec<f32> = (0..q_dim).map(|j| ((j as f32 * 0.193).cos()) * 0.5).collect();

    let mut ws = KernelWorkspace::new(h.max(i_dim).max(q_dim));
    let mut lut_h_a10 = LutBuf::<Arm10Grid>::new(h);
    let mut lut_h_a7 = LutBuf::<Arm7Grid>::new(h);
    let mut lut_q_a10 = LutBuf::<Arm10Grid>::new(q_dim);
    let mut lut_ffn_a10 = LutBuf::<Arm10Grid>::new(h);
    let mut lut_i_a10 = LutBuf::<Arm10Grid>::new(i_dim);

    let mut out_qkog = vec![0.0f32; qkog_dim];
    let mut out_v = vec![0.0f32; kv_dim];
    let mut out_o = vec![0.0f32; h];
    let mut out_ffn = vec![0.0f32; i_dim];
    let mut out_down = vec![0.0f32; h];
    let mut out_logits = vec![0.0f32; meta.vocab_size];

    let mut x_rot_h = x_h.clone();
    let mut x_rot_q = x_q.clone();
    let mut x_rot_ffn = x_ffn_in.clone();

    pool.install(|| {
        // Warmup 1 full pass
        let run_one_token = |x_rot_h: &mut [f32],
                             x_rot_q: &mut [f32],
                             x_rot_ffn: &mut [f32],
                             lut_h_a10: &mut LutBuf<Arm10Grid>,
                             lut_h_a7: &mut LutBuf<Arm7Grid>,
                             lut_q_a10: &mut LutBuf<Arm10Grid>,
                             lut_ffn_a10: &mut LutBuf<Arm10Grid>,
                             lut_i_a10: &mut LutBuf<Arm10Grid>,
                             out_qkog: &mut [f32],
                             out_v: &mut [f32],
                             out_o: &mut [f32],
                             out_ffn: &mut [f32],
                             out_down: &mut [f32],
                             out_logits: &mut [f32],
                             ws: &mut KernelWorkspace|
         -> (f64, f64, usize) {
            let t0 = Instant::now();
            let mut active_sum = 0usize;
            for lv in layers {
                // Attention input: FWHT(H) + Arm10/Arm7 LUTs + qkog + v
                x_rot_h.copy_from_slice(&x_h);
                if let Some(rh) = rad_h {
                    backend.fwht_inplace(x_rot_h, rh, ws).unwrap();
                }
                backend.build_lut_arm10(x_rot_h, lut_h_a10).unwrap();
                backend.build_lut_arm7(x_rot_h, lut_h_a7).unwrap();
                backend.gemv_q2_arm10(&lv.qkog, lut_h_a10, out_qkog).unwrap();
                backend.gemv_q2_arm7_m8(&lv.v, lut_h_a7, out_v).unwrap();

                // Output projection: FWHT(Q) + LUT(Q) + o_proj
                x_rot_q.copy_from_slice(&x_q);
                if let Some(rq) = rad_q {
                    backend.fwht_inplace(x_rot_q, rq, ws).unwrap();
                }
                backend.build_lut_arm10(x_rot_q, lut_q_a10).unwrap();
                backend.gemv_q2_arm10(&lv.o, lut_q_a10, out_o).unwrap();

                // FFN input (distinct post-attn vector): FWHT(H) + LUT(H) + fused sparse ReGLU2
                x_rot_ffn.copy_from_slice(&x_ffn_in);
                if let Some(rh) = rad_h {
                    backend.fwht_inplace(x_rot_ffn, rh, ws).unwrap();
                }
                backend.build_lut_arm10(x_rot_ffn, lut_ffn_a10).unwrap();
                active_sum += backend
                    .ffn_sparse_reglu2(
                        &lv.gate,
                        &lv.up,
                        x_rot_ffn,
                        lut_ffn_a10,
                        &lv.mlp_subln,
                        meta.rms_norm_eps,
                        out_ffn,
                    )
                    .unwrap();

                // Down projection: in-place FWHT(I) on out_ffn (zero 16 KB copy!) + LUT(I) + down_proj
                if let Some(ri) = rad_i {
                    backend.fwht_inplace(out_ffn, ri, ws).unwrap();
                }
                backend.build_lut_arm10(out_ffn, lut_i_a10).unwrap();
                backend.gemv_q2_arm10(&lv.down, lut_i_a10, out_down).unwrap();
            }
            let t1 = Instant::now();
            backend.gemv_q8_0(&lm_head, out_down, out_logits, ws).unwrap();
            let t2 = Instant::now();
            (
                (t1 - t0).as_secs_f64() * 1000.0,
                (t2 - t1).as_secs_f64() * 1000.0,
                active_sum,
            )
        };

        // Warmup
        let _ = run_one_token(
            &mut x_rot_h, &mut x_rot_q, &mut x_rot_ffn, &mut lut_h_a10, &mut lut_h_a7,
            &mut lut_q_a10, &mut lut_ffn_a10, &mut lut_i_a10, &mut out_qkog, &mut out_v,
            &mut out_o, &mut out_ffn, &mut out_down, &mut out_logits, &mut ws,
        );

        // Clean outer-loop timed runs (zero inner-loop QPC overhead!)
        let mut body_ms_sum = 0.0f64;
        let mut head_ms_sum = 0.0f64;
        let mut total_active = 0usize;
        let mut total_rows = 0usize;
        let mut tok_samples: Vec<f64> = Vec::with_capacity(opts.decode_iters);
        let mut thermal = ThermalController::new(opts.max_tok_s);
        let mut max_drift = 0.0f64;
        let soak_start = Instant::now();

        let mut iter = 0usize;
        while iter < opts.decode_iters || (opts.soak_secs > 0.0 && soak_start.elapsed().as_secs_f64() < opts.soak_secs) {
            thermal.begin_token();
            let (b_ms, h_ms, act) = run_one_token(
                &mut x_rot_h, &mut x_rot_q, &mut x_rot_ffn, &mut lut_h_a10, &mut lut_h_a7,
                &mut lut_q_a10, &mut lut_ffn_a10, &mut lut_i_a10, &mut out_qkog, &mut out_v,
                &mut out_o, &mut out_ffn, &mut out_down, &mut out_logits, &mut ws,
            );
            let tot = b_ms + h_ms;
            if let Some(d) = thermal.end_token(tot) {
                if d > max_drift {
                    max_drift = d;
                }
            }
            body_ms_sum += b_ms;
            head_ms_sum += h_ms;
            total_active += act;
            total_rows += layers.len() * i_dim;
            tok_samples.push(tot);
            iter += 1;
        }

        let n_runs = tok_samples.len() as f64;
        let body_ms = body_ms_sum / n_runs;
        let head_ms = head_ms_sum / n_runs;
        let total_ms = body_ms + head_ms;
        let tok_s = 1000.0 / total_ms;
        let active_frac = (total_active as f64) / (total_rows.max(1) as f64);

        // Exact read bytes per token (only tensors actually read in decode pass!)
        let mut exact_bytes: f64 = lm_head.data.len() as f64;
        for lv in layers {
            exact_bytes += (lv.qkog.weights.len() + lv.qkog.scales_f16_bytes.len()) as f64;
            exact_bytes += (lv.v.weights.len() + lv.v.polarity_u32_bytes.len() + lv.v.scales_f16_bytes.len()) as f64;
            exact_bytes += (lv.o.weights.len() + lv.o.scales_f16_bytes.len()) as f64;
            exact_bytes += (lv.gate.weights.len() + lv.gate.scales_f16_bytes.len()) as f64;
            exact_bytes += active_frac * ((lv.up.weights.len() + lv.up.scales_f16_bytes.len()) as f64);
            exact_bytes += (lv.mlp_subln.len() * 4) as f64;
            exact_bytes += (lv.down.weights.len() + lv.down.scales_f16_bytes.len()) as f64;
        }
        let gbps = (exact_bytes / 1e9) / (total_ms / 1000.0);

        // 4-distinct-token T_blk=4 prefill benchmark on both W_gate (H=1024) and W_down (I=4096)
        let mut luts4_h: [LutBuf<Arm10Grid>; 4] = std::array::from_fn(|_| LutBuf::new(h));
        let mut luts4_i: [LutBuf<Arm10Grid>; 4] = std::array::from_fn(|_| LutBuf::new(i_dim));
        for tok in 0..4 {
            let xh_t: Vec<f32> = (0..h).map(|j| (((j + tok * 31) as f32) * 0.173).sin() * 0.5).collect();
            let xi_t: Vec<f32> = (0..i_dim).map(|j| (((j + tok * 47) as f32) * 0.119).cos() * 0.5).collect();
            backend.build_lut_arm10(&xh_t, &mut luts4_h[tok]).unwrap();
            backend.build_lut_arm10(&xi_t, &mut luts4_i[tok]).unwrap();
        }
        let mut p_g: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; i_dim]);
        let mut p_d: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; h]);

        // Warmup T4
        {
            let [g0, g1, g2, g3] = &mut p_g;
            let mut o4 = [g0.as_mut_slice(), g1.as_mut_slice(), g2.as_mut_slice(), g3.as_mut_slice()];
            backend.gemm_q2_arm10_t4(&layers[0].gate, [&luts4_h[0], &luts4_h[1], &luts4_h[2], &luts4_h[3]], &mut o4, &mut ws).unwrap();
        }

        let tp0 = Instant::now();
        for lv in layers {
            for tok in 0..4 {
                backend.gemv_q2_arm10(&lv.gate, &luts4_h[tok], &mut p_g[tok]).unwrap();
                backend.gemv_q2_arm10(&lv.down, &luts4_i[tok], &mut p_d[tok]).unwrap();
            }
        }
        let t_4x1_ms = tp0.elapsed().as_secs_f64() * 1000.0;

        let tp1 = Instant::now();
        for lv in layers {
            {
                let [g0, g1, g2, g3] = &mut p_g;
                let mut o4 = [g0.as_mut_slice(), g1.as_mut_slice(), g2.as_mut_slice(), g3.as_mut_slice()];
                backend.gemm_q2_arm10_t4(&lv.gate, [&luts4_h[0], &luts4_h[1], &luts4_h[2], &luts4_h[3]], &mut o4, &mut ws).unwrap();
            }
            {
                let [d0, d1, d2, d3] = &mut p_d;
                let mut o4 = [d0.as_mut_slice(), d1.as_mut_slice(), d2.as_mut_slice(), d3.as_mut_slice()];
                backend.gemm_q2_arm10_t4(&lv.down, [&luts4_i[0], &luts4_i[1], &luts4_i[2], &luts4_i[3]], &mut o4, &mut ws).unwrap();
            }
        }
        let t_t4_ms = tp1.elapsed().as_secs_f64() * 1000.0;
        let t4_speedup = t_4x1_ms / t_t4_ms.max(1e-6);

        // FWHT latency (with black_box so LLVM cannot DCE!)
        let mut fw_h_us = 0.0f64;
        let mut fw_i_us = 0.0f64;
        if let (Some(rh), Some(ri)) = (rad_h, rad_i) {
            let fw_iters = 500;
            let tf0 = Instant::now();
            for _ in 0..fw_iters {
                backend.fwht_inplace(black_box(&mut x_rot_h), rh, &mut ws).unwrap();
            }
            fw_h_us = (tf0.elapsed().as_secs_f64() * 1e6) / (fw_iters as f64);

            let tf1 = Instant::now();
            for _ in 0..fw_iters {
                backend.fwht_inplace(black_box(&mut out_ffn), ri, &mut ws).unwrap();
            }
            fw_i_us = (tf1.elapsed().as_secs_f64() * 1e6) / (fw_iters as f64);
        }

        let sink = black_box(
            out_logits[0] + out_down[0] + out_qkog[0] + out_v[0] + out_o[0] + p_g[0][0] + p_d[3][0],
        );
        assert!(sink.is_finite(), "Benchmark sink produced non-finite value: {sink}");

        println!(
            "  threads={threads} | linear_decode={tok_s:6.2} tok/s ({total_ms:6.2} ms = body {body_ms:5.2} + lm_head {head_ms:5.2} ms) | \
             BW={gbps:5.2} GB/s | W_up active={:.1}% | T4(4-distinct H+I)={t4_speedup:.2}x ({t_t4_ms:.2} vs {t_4x1_ms:.2} ms) | \
             FWHT({h})={fw_h_us:.1}us FWHT({i_dim})={fw_i_us:.1}us | sink={sink:.3}",
            active_frac * 100.0,
        );
        if max_drift > 0.0 {
            println!("    [THERMAL] Rolling latency drift peaked at +{max_drift:.1}% vs warm baseline");
        }

        // Optional per-stage breakdown pass (--profile)
        if opts.profile {
            let mut lut_ms = 0.0;
            let mut attn_ms = 0.0;
            let mut ffn_ms = 0.0;
            let mut down_ms = 0.0;
            for lv in layers {
                let p0 = Instant::now();
                x_rot_h.copy_from_slice(&x_h);
                if let Some(rh) = rad_h {
                    backend.fwht_inplace(&mut x_rot_h, rh, &mut ws).unwrap();
                }
                backend.build_lut_arm10(&x_rot_h, &mut lut_h_a10).unwrap();
                backend.build_lut_arm7(&x_rot_h, &mut lut_h_a7).unwrap();
                let p1 = Instant::now();
                backend.gemv_q2_arm10(&lv.qkog, &lut_h_a10, &mut out_qkog).unwrap();
                backend.gemv_q2_arm7_m8(&lv.v, &lut_h_a7, &mut out_v).unwrap();
                x_rot_q.copy_from_slice(&x_q);
                if let Some(rq) = rad_q {
                    backend.fwht_inplace(&mut x_rot_q, rq, &mut ws).unwrap();
                }
                backend.build_lut_arm10(&x_rot_q, &mut lut_q_a10).unwrap();
                backend.gemv_q2_arm10(&lv.o, &lut_q_a10, &mut out_o).unwrap();
                let p2 = Instant::now();
                x_rot_ffn.copy_from_slice(&x_ffn_in);
                if let Some(rh) = rad_h {
                    backend.fwht_inplace(&mut x_rot_ffn, rh, &mut ws).unwrap();
                }
                backend.build_lut_arm10(&x_rot_ffn, &mut lut_ffn_a10).unwrap();
                let _ = backend
                    .ffn_sparse_reglu2(
                        &lv.gate,
                        &lv.up,
                        &x_rot_ffn,
                        &lut_ffn_a10,
                        &lv.mlp_subln,
                        meta.rms_norm_eps,
                        &mut out_ffn,
                    )
                    .unwrap();
                let p3 = Instant::now();
                if let Some(ri) = rad_i {
                    backend.fwht_inplace(&mut out_ffn, ri, &mut ws).unwrap();
                }
                backend.build_lut_arm10(&out_ffn, &mut lut_i_a10).unwrap();
                backend.gemv_q2_arm10(&lv.down, &lut_i_a10, &mut out_down).unwrap();
                let p4 = Instant::now();
                lut_ms += (p1 - p0).as_secs_f64() * 1000.0;
                attn_ms += (p2 - p1).as_secs_f64() * 1000.0;
                ffn_ms += (p3 - p2).as_secs_f64() * 1000.0;
                down_ms += (p4 - p3).as_secs_f64() * 1000.0;
            }
            println!(
                "    [PROFILE] attn_lut={lut_ms:.2}ms | attn_qkv_o={attn_ms:.2}ms | ffn_fused={ffn_ms:.2}ms | down={down_ms:.2}ms"
            );
        }
    });
}

fn main() {
    let opts = parse_args();
    let open_opts = RalphOpenOptions {
        verify: if opts.fast_open { VerifyMode::FastLocal } else { VerifyMode::Strict },
        load_in_ram: false,
    };

    let t_open = Instant::now();
    let rf = RalphFile::open_with_options(&opts.path, open_opts).expect("failed to open and validate .ralph file");
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let backend = select_backend();
    let meta = &rf.metadata;
    if meta.num_hidden_layers == 0 {
        eprintln!("Error: model has 0 layers");
        std::process::exit(2);
    }

    let phys_cores = physical_core_count();
    println!("=================================================================================================");
    println!(
        "[bench_m1] File: {} ({:.2} MB / {:.2} MiB, {} tensors, {:?} open in {:.1} ms)",
        opts.path.display(),
        rf.file_size() as f64 / 1e6,
        rf.file_size() as f64 / (1024.0 * 1024.0),
        rf.num_tensors(),
        open_opts.verify,
        open_ms,
    );
    println!(
        "[bench_m1] Model: L={} H={} I={} GQA={}/{} V={} | Backend: {} | PhysCores: {} (excl. KV-attn/Canon/AttnRes)",
        meta.num_hidden_layers,
        meta.hidden_size,
        meta.intermediate_size,
        meta.num_attention_heads,
        meta.num_key_value_heads,
        meta.vocab_size,
        backend.name(),
        phys_cores,
    );
    println!("=================================================================================================");

    let rad_h = if meta.use_fullh {
        Some(rf.get_f32("fullh_rad_h").expect("fullh_rad_h").to_vec())
    } else {
        None
    };
    let rad_q = if meta.use_fullh {
        let q_dim = meta.num_attention_heads * meta.head_dim;
        if q_dim == meta.hidden_size {
            rad_h.clone()
        } else {
            Some(rf.get_f32("fullh_rad_q").expect("fullh_rad_q").to_vec())
        }
    } else {
        None
    };
    let rad_i = if meta.use_fullh {
        Some(rf.get_f32("fullh_rad_i").expect("fullh_rad_i").to_vec())
    } else {
        None
    };

    let mut layers = Vec::with_capacity(meta.num_hidden_layers);
    for li in 0..meta.num_hidden_layers {
        let p = format!("l{li:02}");
        layers.push(LayerViews {
            qkog: rf.get_q2_arm10(&format!("{p}.attn.qkog")).expect("qkog"),
            v: rf.get_q2_arm7_m8(&format!("{p}.attn.v")).expect("v"),
            o: rf.get_q2_arm10(&format!("{p}.attn.o")).expect("o"),
            gate: rf.get_q2_arm10(&format!("{p}.mlp.gate")).expect("gate"),
            up: rf.get_q2_arm10_sparse_row(&format!("{p}.mlp.up")).expect("up"),
            down: rf.get_q2_arm10(&format!("{p}.mlp.down")).expect("down"),
            mlp_subln: rf.get_f32(&format!("{p}.mlp.sub_norm")).expect("sub_norm").to_vec(),
        });
    }

    for (idx, &t) in [1usize, 2, 4].iter().enumerate() {
        if idx > 0 && opts.cooldown_ms > 0 {
            std::thread::sleep(Duration::from_millis(opts.cooldown_ms));
        }
        bench_with_threads(
            &rf,
            &layers,
            backend,
            rad_h.as_deref(),
            rad_q.as_deref(),
            rad_i.as_deref(),
            t,
            &opts,
        );
    }
}
