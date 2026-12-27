//! `ralph.exe` — Native 2.00-Bit CPU Inference CLI & OpenAI-Compatible Server for `RalphForCausalLM`.
//!
//! Subcommands:
//!   ralph run   --model <file.ralph> [--tokenizer <tok.json>] [--prompt <text> | --chat] ...
//!   ralph serve --model <file.ralph> [--tokenizer <tok.json>] [--host 127.0.0.1] [--port 8080] ...
//!   ralph bench --model <file.ralph> [--prompt-len 128] [--gen-len 64] [--ctx-len N] ...

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ralph_engine::format::{RalphOpenOptions, VerifyMode};
use ralph_engine::model::{RalphModel, Sampler, SamplingParams};
use ralph_engine::runtime::{build_pinned_pool_with_masks, CpuTopology, ThermalController};
use ralph_engine::server::{serve, ServerConfig};
use ralph_engine::tokenizer::{ChatMessage, RalphTokenizer, StreamingDecoder};

fn print_usage() {
    println!(
        "ralph — Hardware-Native 2.00-Bit Inference Engine for RalphForCausalLM (v0.1.0)\n\
         \n\
         USAGE:\n\
           ralph run   --model <file.ralph> [OPTIONS]\n\
           ralph serve --model <file.ralph> [OPTIONS]\n\
           ralph bench --model <file.ralph> [OPTIONS]\n\
         \n\
         COMMON OPTIONS:\n\
           --model <path>         Path to .ralph binary model\n\
           --tokenizer <path>     Path to HuggingFace tokenizer.json (default: sibling tokenizer.json)\n\
           --threads <N|auto>     Decode worker threads 1..=64 or 'auto' BW probe (default: auto, P-cores only)\n\
           --threads-batch <N|auto> Prefill batch threads 1..=64 or 'auto' (default: auto, all P-cores; +E with --all-cores)\n\
           --all-cores            Opt in to using E-cores alongside P-cores on hybrid CPUs\n\
           --ctx-len <N>          Override max context length (>= 16, <= max_position_embeddings)\n\
           --max-tok-s <F>        Thermal pacing cap in [0.1, 1000.0] tokens/sec\n\
           --fast-open            Skip full payload SHA-256 on trusted local files\n\
           --in-ram               Load .ralph into 64B-aligned RAM (immune to mmap/TOCTOU)\n\
         \n\
         RUN OPTIONS:\n\
           --prompt <text>        Single-shot text prompt (mutually exclusive with --chat)\n\
           --chat                 Interactive multi-turn ChatML REPL (keeps KV cache live)\n\
           --system <text>        Optional system prompt for --chat mode\n\
           --max-tokens <N>       Max tokens to generate >= 1 (default: 128)\n\
           --temp <F>             Sampling temperature [0.0, 100.0] (alias: --temperature, default: 0.0 greedy)\n\
           --top-p <F>            Nucleus sampling top-p [0.0, 1.0] (default: 0.9)\n\
           --top-k <N>            Top-k sampling cap (default: 40)\n\
           --rep-penalty <F>      Repetition penalty [1.0, 10.0] (default: 1.0)\n\
           --seed <N>             PRNG seed (default: 42)\n\
         \n\
         SERVE OPTIONS:\n\
           --host <ip>            Bind address (default: 127.0.0.1)\n\
           --port <N>             Port (default: 8080)\n\
           --model-name <name>    Model ID reported by /v1/models (default: model file stem)\n\
           --cors-origin <orig>   Optional allowed browser CORS origin (disabled by default)\n\
         \n\
         BENCH OPTIONS:\n\
           --prompt-len <N>       Synthetic prefill length (default: 128)\n\
           --gen-len <N>          Decode tokens to benchmark (default: 64)\n\
           --soak-secs <N>        Optional steady-state thermal soak duration in seconds"
    );
}

fn resolve_tokenizer_path(model_path: &Path, explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(p);
    }
    if let Some(parent) = model_path.parent() {
        let sib = parent.join("tokenizer.json");
        if sib.exists() {
            return Ok(sib);
        }
    }
    Err("Missing --tokenizer <path/to/tokenizer.json> (and no sibling tokenizer.json found next to model)".into())
}

#[derive(Debug, Clone, Copy)]
enum ThreadOpt {
    Auto,
    Fixed(usize),
}

fn parse_thread_opt(val: &str) -> Result<ThreadOpt, String> {
    if val.eq_ignore_ascii_case("auto") {
        Ok(ThreadOpt::Auto)
    } else {
        let n: usize = val.parse().map_err(|_| "Invalid --threads (expected 1..=64 or 'auto')")?;
        Ok(ThreadOpt::Fixed(n))
    }
}

fn resolve_pool_config(opt: ThreadOpt, all_cores: bool) -> Result<(usize, Vec<usize>, String), String> {
    if all_cores {
        let topo = CpuTopology::detect_fast();
        let masks = topo.all_core_masks();
        let threads = match opt {
            ThreadOpt::Auto => topo.total_physical_cores.clamp(1, 64),
            ThreadOpt::Fixed(n) => n,
        };
        let label = if topo.is_hybrid {
            format!(
                "all-cores P={}+E={}",
                topo.p_core_masks.len(),
                topo.e_core_masks.len()
            )
        } else {
            format!("all-cores P={}", topo.p_core_masks.len())
        };
        Ok((threads, masks, label))
    } else {
        let owned_fast;
        let topo: &CpuTopology = match opt {
            ThreadOpt::Auto => CpuTopology::detect(),
            ThreadOpt::Fixed(_) => {
                owned_fast = CpuTopology::detect_fast();
                &owned_fast
            }
        };
        let threads = match opt {
            ThreadOpt::Auto => topo.recommended_decode_threads.clamp(1, 64),
            ThreadOpt::Fixed(n) => n,
        };
        let mode = match opt {
            ThreadOpt::Auto => "auto",
            ThreadOpt::Fixed(_) => "fixed",
        };
        let label = if topo.is_hybrid {
            format!(
                "{mode}, P={}, E={} skipped",
                topo.p_core_masks.len(),
                topo.e_core_masks.len()
            )
        } else {
            format!("{mode}, P={}", topo.p_core_masks.len())
        };
        Ok((threads, topo.p_core_masks.clone(), label))
    }
}

fn resolve_batch_pool_config(
    opt: ThreadOpt,
    decode_threads: usize,
    all_cores: bool,
) -> Result<(usize, Vec<usize>, String), String> {
    let topo = CpuTopology::detect_fast();
    let p_count = topo.p_core_masks.len().max(1);
    let threads = match opt {
        ThreadOpt::Auto => {
            let base = if all_cores {
                topo.total_physical_cores
            } else {
                p_count
            };
            base.max(decode_threads).clamp(1, 64)
        }
        ThreadOpt::Fixed(n) => n,
    };
    if threads == 0 || threads > 64 {
        return Err(format!("--threads-batch={threads} must be in 1..=64"));
    }
    let use_all = all_cores || threads > p_count;
    let masks = if use_all {
        topo.all_core_masks()
    } else {
        topo.p_core_masks.clone()
    };
    let mode = match opt {
        ThreadOpt::Auto => "auto",
        ThreadOpt::Fixed(_) => "fixed",
    };
    let label = if topo.is_hybrid && use_all {
        format!(
            "prefill: {mode}, P={}+E={}",
            topo.p_core_masks.len(),
            topo.e_core_masks.len()
        )
    } else if topo.is_hybrid {
        format!(
            "prefill: {mode}, P={}, E={} skipped",
            topo.p_core_masks.len(),
            topo.e_core_masks.len()
        )
    } else {
        format!("prefill: {mode}, P={}", topo.p_core_masks.len())
    };
    Ok((threads, masks, label))
}

fn validate_common_args(
    threads: usize,
    ctx_len: Option<usize>,
    max_tok_s: Option<f64>,
) -> Result<(), String> {
    if threads == 0 || threads > 64 {
        return Err(format!("--threads={threads} must be in 1..=64"));
    }
    if let Some(c) = ctx_len {
        if c < 16 {
            return Err(format!("--ctx-len={c} must be >= 16"));
        }
    }
    if let Some(m) = max_tok_s {
        if !m.is_finite() || !(0.1..=1000.0).contains(&m) {
            return Err(format!("--max-tok-s={m} must be finite in [0.1, 1000.0]"));
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }
    if args[0] == "--version" || args[0] == "-V" {
        println!("ralph 0.1.0");
        return;
    }

    let sub = args[0].as_str();
    let res = match sub {
        "run" => cmd_run(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => Err(format!("Unknown subcommand '{other}'. Run `ralph --help` for usage.")),
    };
    if let Err(e) = res {
        eprintln!("[ralph] ERROR: {e}");
        std::process::exit(1);
    }
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("Missing value for {flag}"))
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut tok_path: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut chat_mode = false;
    let mut system_prompt =
        String::from("You are Ralph, a concise, accurate, and helpful AI assistant.");
    let mut max_tokens = 128usize;
    let mut sampling = SamplingParams::default();
    let mut thread_opt = ThreadOpt::Auto;
    let mut batch_thread_opt = ThreadOpt::Auto;
    let mut all_cores = false;
    let mut ctx_len: Option<usize> = None;
    let mut max_tok_s: Option<f64> = None;
    let mut fast_open = false;
    let mut in_ram = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?)),
            "--tokenizer" => tok_path = Some(PathBuf::from(next_arg(args, &mut i, "--tokenizer")?)),
            "--prompt" | "-p" => prompt = Some(next_arg(args, &mut i, "--prompt")?.to_string()),
            "--chat" => chat_mode = true,
            "--system" => system_prompt = next_arg(args, &mut i, "--system")?.to_string(),
            "--max-tokens" | "-n" => {
                max_tokens = next_arg(args, &mut i, "--max-tokens")?
                    .parse()
                    .map_err(|_| "Invalid --max-tokens")?;
            }
            "--temp" | "--temperature" => {
                let flag = args[i].as_str();
                sampling.temperature = next_arg(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid --temp/--temperature")?;
            }
            "--top-p" => {
                sampling.top_p = next_arg(args, &mut i, "--top-p")?
                    .parse()
                    .map_err(|_| "Invalid --top-p")?;
            }
            "--top-k" => {
                sampling.top_k = next_arg(args, &mut i, "--top-k")?
                    .parse()
                    .map_err(|_| "Invalid --top-k")?;
            }
            "--rep-penalty" => {
                sampling.repetition_penalty = next_arg(args, &mut i, "--rep-penalty")?
                    .parse()
                    .map_err(|_| "Invalid --rep-penalty")?;
            }
            "--seed" => {
                sampling.seed = next_arg(args, &mut i, "--seed")?
                    .parse()
                    .map_err(|_| "Invalid --seed")?;
            }
            "--threads" | "-t" => {
                thread_opt = parse_thread_opt(next_arg(args, &mut i, "--threads")?)?;
            }
            "--threads-batch" => {
                batch_thread_opt = parse_thread_opt(next_arg(args, &mut i, "--threads-batch")?)?;
            }
            "--all-cores" => all_cores = true,
            "--ctx-len" => {
                ctx_len = Some(
                    next_arg(args, &mut i, "--ctx-len")?
                        .parse()
                        .map_err(|_| "Invalid --ctx-len")?,
                );
            }
            "--max-tok-s" => {
                max_tok_s = Some(
                    next_arg(args, &mut i, "--max-tok-s")?
                        .parse()
                        .map_err(|_| "Invalid --max-tok-s")?,
                );
            }
            "--fast-open" => fast_open = true,
            "--in-ram" => in_ram = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("Unknown argument for `ralph run`: {other}")),
        }
        i += 1;
    }

    let (threads, core_masks, topo_label) = resolve_pool_config(thread_opt, all_cores)?;
    validate_common_args(threads, ctx_len, max_tok_s)?;
    let (batch_threads, batch_masks, batch_label) =
        resolve_batch_pool_config(batch_thread_opt, threads, all_cores)?;
    if max_tokens == 0 {
        return Err("--max-tokens must be >= 1".into());
    }
    if chat_mode && prompt.is_some() {
        return Err("--chat and --prompt cannot be used together".into());
    }
    sampling.validate().map_err(|e| e.to_string())?;

    let model_path = model_path.ok_or("Missing required --model <file.ralph>")?;
    let tok_path = resolve_tokenizer_path(&model_path, tok_path)?;

    let t_open = Instant::now();
    let opts = RalphOpenOptions {
        verify: if fast_open {
            VerifyMode::FastLocal
        } else {
            VerifyMode::Strict
        },
        load_in_ram: in_ram,
    };
    let model = RalphModel::open(&model_path, opts).map_err(|e| e.to_string())?;
    let tokenizer = RalphTokenizer::from_file(&tok_path).map_err(|e| e.to_string())?;
    if tokenizer.vocab_size() > model.metadata().vocab_size {
        return Err(format!(
            "Tokenizer vocab_size ({}) exceeds model vocab_size ({})",
            tokenizer.vocab_size(),
            model.metadata().vocab_size
        ));
    }
    let pool = Arc::new(build_pinned_pool_with_masks(threads, &core_masks).map_err(|e| e.to_string())?);
    let prefill_pool = if batch_threads == threads && batch_masks == core_masks {
        Arc::clone(&pool)
    } else {
        Arc::new(
            build_pinned_pool_with_masks(batch_threads, &batch_masks)
                .map_err(|e| e.to_string())?,
        )
    };
    let mut kv = model.new_kv_cache(ctx_len).map_err(|e| e.to_string())?;
    let mut ws = model.new_workspace(&kv).map_err(|e| e.to_string())?;
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "[ralph] Loaded {:.2} MB | backend={} | threads={} (decode: {}) | batch={} ({}) | KV={:.2} MB ({} ctx) | open={:.1} ms",
        model.file_size() as f64 / 1e6,
        model.backend_name(),
        threads,
        topo_label,
        batch_threads,
        batch_label,
        kv.kv_memory_bytes() as f64 / 1e6,
        kv.max_pos,
        open_ms
    );

    let eos_id = model.metadata().eos_token_id;
    let im_end = tokenizer.im_end_id;
    let eot = tokenizer.endoftext_id;

    let mut sampler = Sampler::new(sampling).map_err(|e| e.to_string())?;
    let mut thermal = ThermalController::new(max_tok_s);

    if chat_mode {
        eprintln!("[ralph] Interactive chat mode (type /reset to clear KV cache, /exit to quit).");
        let nl_toks = tokenizer.encode("\n", false);
        let mut history: Vec<u32> = Vec::new();
        let mut seeded_sys = false;
        let stdin = io::stdin();
        let mut stdout = io::stdout();

        loop {
            print!("\nYou> ");
            let _ = stdout.flush();
            let mut line = String::new();
            if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "/exit" || trimmed == "/quit" {
                break;
            }
            if trimmed == "/reset" {
                kv.reset();
                history.clear();
                seeded_sys = false;
                eprintln!("[ralph] Context cleared.");
                continue;
            }

            let build_turn = |with_sys: bool| -> Result<Vec<u32>, String> {
                let mut msgs = Vec::with_capacity(2);
                if with_sys {
                    msgs.push(ChatMessage {
                        role: "system".into(),
                        content: system_prompt.clone(),
                    });
                }
                msgs.push(ChatMessage {
                    role: "user".into(),
                    content: trimmed.to_string(),
                });
                tokenizer
                    .encode_chatml(&msgs, true)
                    .map_err(|e| e.to_string())
            };

            let mut turn_toks = build_turn(!seeded_sys)?;
            if kv
                .seq_len
                .checked_add(turn_toks.len())
                .is_none_or(|end| end >= kv.max_pos)
            {
                eprintln!("[ralph] Context limit reached; resetting KV cache for fresh turn.");
                kv.reset();
                history.clear();
                seeded_sys = false;
                turn_toks = build_turn(true)?;
                if turn_toks.len() >= kv.max_pos {
                    eprintln!(
                        "[ralph] ERROR: single turn ({} tok) >= max context ({}). Shorten input.",
                        turn_toks.len(),
                        kv.max_pos
                    );
                    continue;
                }
            }
            seeded_sys = true;

            prefill_pool.install(|| model.prefill(&turn_toks, &mut kv, &mut ws))
                .map_err(|e| e.to_string())?;
            history.extend_from_slice(&turn_toks);

            print!("Ralph> ");
            let _ = stdout.flush();
            let mut dec = StreamingDecoder::new(&tokenizer, true);
            let mut gen_n = 0usize;
            let mut decode_steps = 0usize;
            let mut stopped_tok: Option<u32> = None;
            let mut last_printed: Option<u32> = None;
            let mut max_drift: Option<f64> = None;
            let mut t_dec_start: Option<Instant> = None;
            let limit = max_tokens.min(kv.max_pos.saturating_sub(kv.seq_len));

            for step in 0..limit {
                thermal.begin_token();
                let t_tok = Instant::now();
                let next = sampler.sample(&mut ws.logits, &history).map_err(|e| e.to_string())?;
                if next == eos_id || Some(next) == im_end || Some(next) == eot {
                    stopped_tok = Some(next);
                    break;
                }
                gen_n += 1;
                history.push(next);
                last_printed = Some(next);
                let s = dec.push(next);
                if !s.is_empty() {
                    print!("{s}");
                    let _ = stdout.flush();
                }
                if step + 1 < limit {
                    if t_dec_start.is_none() {
                        t_dec_start = Some(Instant::now());
                    }
                    pool.install(|| model.forward_token(next, &mut kv, &mut ws, true))
                        .map_err(|e| e.to_string())?;
                    decode_steps += 1;
                }
                if let Some(d) = thermal.end_token(t_tok.elapsed().as_secs_f64() * 1000.0) {
                    max_drift = Some(max_drift.map_or(d, |c| c.max(d)));
                }
            }
            let tail = dec.finish();
            if !tail.is_empty() {
                print!("{tail}");
            }
            println!();

            // Cleanly close turn in KV+Canon state WITHOUT computing ~53 MB lm_head logits:
            // If exited on max_tokens limit, feed the last printed token first before <|im_end|>\n.
            if stopped_tok.is_none() {
                if let Some(last) = last_printed {
                    if kv.seq_len < kv.max_pos {
                        pool.install(|| model.forward_token(last, &mut kv, &mut ws, false))
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
            if let Some(ime) = im_end {
                if kv.seq_len < kv.max_pos {
                    pool.install(|| model.forward_token(ime, &mut kv, &mut ws, false))
                        .map_err(|e| e.to_string())?;
                    history.push(ime);
                }
            }
            for &nt in &nl_toks {
                if kv.seq_len >= kv.max_pos {
                    break;
                }
                pool.install(|| model.forward_token(nt, &mut kv, &mut ws, false))
                    .map_err(|e| e.to_string())?;
                history.push(nt);
            }

            let dec_tok_s = match t_dec_start {
                Some(t0) if decode_steps > 0 => {
                    decode_steps as f64 / t0.elapsed().as_secs_f64().max(1e-6)
                }
                _ => 0.0,
            };
            eprintln!(
                "[ralph] {gen_n} tok ({decode_steps} decode steps @ {:.2} tok/s | ctx={}/{})",
                dec_tok_s, kv.seq_len, kv.max_pos
            );
            if let Some(d) = max_drift {
                eprintln!("[ralph] Thermal notice: rolling latency drifted +{d:.1}% (consider --max-tok-s)");
            }
        }
        return Ok(());
    }

    let (display_prompt, prompt_tokens) = match prompt {
        Some(p) => {
            let ids = tokenizer.encode(&p, false);
            (p, ids)
        }
        None => {
            let msgs = [ChatMessage {
                role: "user".into(),
                content: "Hello!".into(),
            }];
            let ids = tokenizer
                .encode_chatml(&msgs, true)
                .map_err(|e| e.to_string())?;
            (String::from("Hello!\n"), ids)
        }
    };
    if prompt_tokens.is_empty() {
        return Err("Prompt encoded to 0 tokens".into());
    }
    let prompt_len = prompt_tokens.len();
    if prompt_len >= kv.max_pos {
        return Err(format!(
            "Prompt length {} >= max context {}",
            prompt_len, kv.max_pos
        ));
    }

    let t_pre = Instant::now();
    let pre_st = prefill_pool
        .install(|| model.prefill(&prompt_tokens, &mut kv, &mut ws))
        .map_err(|e| e.to_string())?;
    let pre_s = t_pre.elapsed().as_secs_f64().max(1e-6);

    let mut dec = StreamingDecoder::new(&tokenizer, true);
    let mut history = prompt_tokens; // moved directly without clone
    let mut stdout = io::stdout();

    print!("{display_prompt}");
    let _ = stdout.flush();

    let limit = max_tokens.min(kv.max_pos.saturating_sub(kv.seq_len));
    let mut gen_n = 0usize;
    let mut decode_steps = 0usize;
    let mut dec_active = pre_st.active_ffn_rows;
    let mut dec_total = pre_st.total_ffn_rows;
    let mut max_drift: Option<f64> = None;
    let mut t_dec_start: Option<Instant> = None;

    for step in 0..limit {
        thermal.begin_token();
        let t_tok = Instant::now();
        let next = sampler.sample(&mut ws.logits, &history).map_err(|e| e.to_string())?;
        if next == eos_id || Some(next) == im_end || Some(next) == eot {
            break;
        }
        gen_n += 1;
        history.push(next);
        let piece = dec.push(next);
        if !piece.is_empty() {
            print!("{piece}");
            let _ = stdout.flush();
        }
        if step + 1 < limit {
            if t_dec_start.is_none() {
                t_dec_start = Some(Instant::now());
            }
            let st = pool
                .install(|| model.forward_token(next, &mut kv, &mut ws, true))
                .map_err(|e| e.to_string())?;
            decode_steps += 1;
            dec_active += st.active_ffn_rows;
            dec_total += st.total_ffn_rows;
        }
        if let Some(d) = thermal.end_token(t_tok.elapsed().as_secs_f64() * 1000.0) {
            max_drift = Some(max_drift.map_or(d, |cur| cur.max(d)));
        }
    }
    let tail = dec.finish();
    if !tail.is_empty() {
        print!("{tail}");
    }
    println!();

    let (dec_tok_s, ms_per_tok) = match t_dec_start {
        Some(t0) if decode_steps > 0 => {
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            (decode_steps as f64 / dt, (dt * 1000.0) / decode_steps as f64)
        }
        _ => (0.0, 0.0),
    };
    let active_pct = if dec_total == 0 {
        0.0
    } else {
        100.0 * (dec_active as f64) / (dec_total as f64)
    };
    eprintln!(
        "[ralph] Prefill: {} tok @ {:.2} tok/s ({:.1} ms) | Decode: {} tok ({} fwd @ {:.2} tok/s, {:.2} ms/tok) | FFN active: {:.1}%",
        prompt_len,
        prompt_len as f64 / pre_s,
        pre_s * 1000.0,
        gen_n,
        decode_steps,
        dec_tok_s,
        ms_per_tok,
        active_pct
    );
    if let Some(d) = max_drift {
        eprintln!("[ralph] Thermal notice: rolling latency drifted +{d:.1}% (consider --max-tok-s)");
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut tok_path: Option<PathBuf> = None;
    let mut host = String::from("127.0.0.1");
    let mut port = 8080u16;
    let mut model_name: Option<String> = None;
    let mut cors_origin: Option<String> = None;
    let mut thread_opt = ThreadOpt::Auto;
    let mut batch_thread_opt = ThreadOpt::Auto;
    let mut all_cores = false;
    let mut ctx_len: Option<usize> = None;
    let mut max_tok_s: Option<f64> = None;
    let mut fast_open = false;
    let mut in_ram = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?)),
            "--tokenizer" => tok_path = Some(PathBuf::from(next_arg(args, &mut i, "--tokenizer")?)),
            "--host" => host = next_arg(args, &mut i, "--host")?.to_string(),
            "--port" => {
                port = next_arg(args, &mut i, "--port")?
                    .parse()
                    .map_err(|_| "Invalid --port")?;
            }
            "--model-name" => model_name = Some(next_arg(args, &mut i, "--model-name")?.to_string()),
            "--cors-origin" => {
                cors_origin = Some(next_arg(args, &mut i, "--cors-origin")?.to_string());
            }
            "--threads" | "-t" => {
                thread_opt = parse_thread_opt(next_arg(args, &mut i, "--threads")?)?;
            }
            "--threads-batch" => {
                batch_thread_opt = parse_thread_opt(next_arg(args, &mut i, "--threads-batch")?)?;
            }
            "--all-cores" => all_cores = true,
            "--ctx-len" => {
                ctx_len = Some(
                    next_arg(args, &mut i, "--ctx-len")?
                        .parse()
                        .map_err(|_| "Invalid --ctx-len")?,
                );
            }
            "--max-tok-s" => {
                max_tok_s = Some(
                    next_arg(args, &mut i, "--max-tok-s")?
                        .parse()
                        .map_err(|_| "Invalid --max-tok-s")?,
                );
            }
            "--fast-open" => fast_open = true,
            "--in-ram" => in_ram = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("Unknown argument for `ralph serve`: {other}")),
        }
        i += 1;
    }

    let (threads, _core_masks, _topo_label) = resolve_pool_config(thread_opt, all_cores)?;
    validate_common_args(threads, ctx_len, max_tok_s)?;
    let (batch_threads, _batch_masks, _batch_label) =
        resolve_batch_pool_config(batch_thread_opt, threads, all_cores)?;

    let model_path = model_path.ok_or("Missing required --model <file.ralph>")?;
    let tok_path = resolve_tokenizer_path(&model_path, tok_path)?;
    let opts = RalphOpenOptions {
        verify: if fast_open {
            VerifyMode::FastLocal
        } else {
            VerifyMode::Strict
        },
        load_in_ram: in_ram,
    };
    let model = Arc::new(RalphModel::open(&model_path, opts).map_err(|e| e.to_string())?);
    let tokenizer = Arc::new(RalphTokenizer::from_file(&tok_path).map_err(|e| e.to_string())?);
    if tokenizer.vocab_size() > model.metadata().vocab_size {
        return Err(format!(
            "Tokenizer vocab_size ({}) exceeds model vocab_size ({})",
            tokenizer.vocab_size(),
            model.metadata().vocab_size
        ));
    }

    let model_name = model_name.unwrap_or_else(|| {
        model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("ralph")
            .to_string()
    });
    serve(
        model,
        tokenizer,
        ServerConfig {
            host,
            port,
            model_name,
            threads,
            threads_batch: batch_threads,
            all_cores,
            ctx_len,
            max_tok_s,
            cors_origin,
        },
    )
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut prompt_len = 128usize;
    let mut gen_len = 64usize;
    let mut thread_opt = ThreadOpt::Auto;
    let mut batch_thread_opt = ThreadOpt::Auto;
    let mut all_cores = false;
    let mut ctx_len: Option<usize> = None;
    let mut max_tok_s: Option<f64> = None;
    let mut soak_secs = 0u64;
    let mut fast_open = false;
    let mut in_ram = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?)),
            "--prompt-len" => {
                prompt_len = next_arg(args, &mut i, "--prompt-len")?
                    .parse()
                    .map_err(|_| "Invalid --prompt-len")?;
            }
            "--gen-len" => {
                gen_len = next_arg(args, &mut i, "--gen-len")?
                    .parse()
                    .map_err(|_| "Invalid --gen-len")?;
            }
            "--threads" | "-t" => {
                thread_opt = parse_thread_opt(next_arg(args, &mut i, "--threads")?)?;
            }
            "--threads-batch" => {
                batch_thread_opt = parse_thread_opt(next_arg(args, &mut i, "--threads-batch")?)?;
            }
            "--all-cores" => all_cores = true,
            "--ctx-len" => {
                ctx_len = Some(
                    next_arg(args, &mut i, "--ctx-len")?
                        .parse()
                        .map_err(|_| "Invalid --ctx-len")?,
                );
            }
            "--max-tok-s" => {
                max_tok_s = Some(
                    next_arg(args, &mut i, "--max-tok-s")?
                        .parse()
                        .map_err(|_| "Invalid --max-tok-s")?,
                );
            }
            "--soak-secs" => {
                soak_secs = next_arg(args, &mut i, "--soak-secs")?
                    .parse()
                    .map_err(|_| "Invalid --soak-secs")?;
            }
            "--fast-open" => fast_open = true,
            "--in-ram" => in_ram = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("Unknown argument for `ralph bench`: {other}")),
        }
        i += 1;
    }

    let (threads, core_masks, topo_label) = resolve_pool_config(thread_opt, all_cores)?;
    validate_common_args(threads, ctx_len, max_tok_s)?;
    let (batch_threads, batch_masks, batch_label) =
        resolve_batch_pool_config(batch_thread_opt, threads, all_cores)?;

    let model_path = model_path.ok_or("Missing required --model <file.ralph>")?;
    let t_open = Instant::now();
    let opts = RalphOpenOptions {
        verify: if fast_open {
            VerifyMode::FastLocal
        } else {
            VerifyMode::Strict
        },
        load_in_ram: in_ram,
    };
    let model = RalphModel::open(&model_path, opts).map_err(|e| e.to_string())?;
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let pool = Arc::new(build_pinned_pool_with_masks(threads, &core_masks).map_err(|e| e.to_string())?);
    let prefill_pool = if batch_threads == threads && batch_masks == core_masks {
        Arc::clone(&pool)
    } else {
        Arc::new(
            build_pinned_pool_with_masks(batch_threads, &batch_masks)
                .map_err(|e| e.to_string())?,
        )
    };
    let mut kv = model.new_kv_cache(ctx_len).map_err(|e| e.to_string())?;
    let mut ws = model.new_workspace(&kv).map_err(|e| e.to_string())?;
    let m = model.metadata();

    let total_req = prompt_len
        .checked_add(gen_len)
        .ok_or("prompt_len + gen_len overflow")?;
    if prompt_len == 0 || total_req > kv.max_pos {
        return Err(format!(
            "prompt_len({prompt_len}) + gen_len({gen_len}) exceeds max_pos({})",
            kv.max_pos
        ));
    }

    let prompt_toks: Vec<u32> = (0..prompt_len)
        .map(|k| ((k * 131 + 7) % m.vocab_size) as u32)
        .collect();

    println!("==============================================================================");
    println!(
        "Ralph End-to-End CPU Benchmark (L={}, H={}, I={}, nq={}, nkv={}, ffn={})",
        m.num_hidden_layers,
        m.hidden_size,
        m.intermediate_size,
        m.num_attention_heads,
        m.num_key_value_heads,
        m.ffn_type
    );
    println!(
        "  File      : {:.2} MB ({:.2} MiB) | open={:.1} ms ({})",
        model.file_size() as f64 / 1e6,
        model.file_size() as f64 / (1024.0 * 1024.0),
        open_ms,
        if fast_open {
            "FastLocal"
        } else {
            "Strict SHA-256"
        }
    );
    println!(
        "  Backend   : {} | Threads: {} (decode: {}) | Batch: {} ({})",
        model.backend_name(),
        threads,
        topo_label,
        batch_threads,
        batch_label
    );
    println!(
        "  KV Cache  : {:.2} MB FP16 ({} ctx, SWA W={}, Global every {})",
        kv.kv_memory_bytes() as f64 / 1e6,
        kv.max_pos,
        m.swa_window_size,
        m.global_attn_every
    );

    // Warmup 1 token then reset
    let _ = pool.install(|| model.forward_token(1, &mut kv, &mut ws, true));
    kv.reset();

    // 1. Prefill benchmark (tiled AVX-VNNI M<=32 / T_blk = 4)
    let t_pre = Instant::now();
    let pre_st = prefill_pool
        .install(|| model.prefill(&prompt_toks, &mut kv, &mut ws))
        .map_err(|e| e.to_string())?;
    let pre_s = t_pre.elapsed().as_secs_f64().max(1e-6);
    let pre_tok_s = (prompt_len as f64) / pre_s;

    // 2. Decode benchmark (real full-layer decode + attention + KV + lm_head)
    let mut sampler = Sampler::new(SamplingParams::default()).map_err(|e| e.to_string())?;
    let mut thermal = ThermalController::new(max_tok_s);
    let mut dec_active = 0usize;
    let mut dec_total = 0usize;
    let mut sink = 0.0f64;

    let t_dec = Instant::now();
    for _ in 0..gen_len {
        thermal.begin_token();
        let t_tok = Instant::now();
        let next = sampler.sample(&mut ws.logits, &[]).map_err(|e| e.to_string())?;
        sink += ws.logits[next as usize] as f64;
        let st = pool
            .install(|| model.forward_token(next, &mut kv, &mut ws, true))
            .map_err(|e| e.to_string())?;
        dec_active += st.active_ffn_rows;
        dec_total += st.total_ffn_rows;
        let _ = thermal.end_token(t_tok.elapsed().as_secs_f64() * 1000.0);
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
    let dec_tok_s = (gen_len as f64) / dec_s;
    let ms_per_tok = (dec_s * 1000.0) / (gen_len.max(1) as f64);
    let active_pct = if dec_total == 0 {
        pre_st.active_pct()
    } else {
        100.0 * (dec_active as f64) / (dec_total as f64)
    };

    std::hint::black_box(sink);
    if !sink.is_finite() {
        return Err("Non-finite logits detected during benchmark!".into());
    }

    println!(
        "  Prefill   : {} tok in {:.1} ms => {:.2} tok/s",
        prompt_len,
        pre_s * 1000.0,
        pre_tok_s
    );
    println!(
        "  Decode    : {} tok in {:.1} ms => {:.2} tok/s ({:.2} ms/tok) | FFN active: {:.1}%",
        gen_len,
        dec_s * 1000.0,
        dec_tok_s,
        ms_per_tok,
        active_pct
    );

    if soak_secs > 0 {
        kv.reset();
        let soak_start = Instant::now();
        let mut soak_toks = 0usize;
        let mut max_drift = 0.0f64;
        let mut soak_therm = ThermalController::new(max_tok_s);
        while soak_start.elapsed().as_secs() < soak_secs {
            if kv.seq_len >= kv.max_pos {
                kv.reset();
            }
            soak_therm.begin_token();
            let t0 = Instant::now();
            let tok = ((soak_toks * 37 + 3) % m.vocab_size) as u32;
            pool.install(|| model.forward_token(tok, &mut kv, &mut ws, true))
                .map_err(|e| e.to_string())?;
            soak_toks += 1;
            if let Some(d) = soak_therm.end_token(t0.elapsed().as_secs_f64() * 1000.0) {
                if d > max_drift {
                    max_drift = d;
                }
            }
        }
        let elapsed = soak_start.elapsed().as_secs_f64().max(1e-6);
        println!(
            "  Soak      : {}s | {} tok @ {:.2} tok/s | max thermal drift: +{:.1}%",
            soak_secs,
            soak_toks,
            soak_toks as f64 / elapsed,
            max_drift
        );
    }
    println!("==============================================================================");
    Ok(())
}
