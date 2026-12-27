//! OpenAI-compatible HTTP/1.1 + SSE server (`ralph serve`).
//!
//! Plugs directly into Open WebUI, AnythingLLM, Continue, Cline, and standard OpenAI SDKs:
//!   - `GET  /health`
//!   - `GET  /v1/models`
//!   - `POST /v1/chat/completions` (supports both `stream: true` SSE and `stream: false` JSON)
//!   - `OPTIONS *` (CORS preflight when `--cors-origin` is explicitly configured)
//!
//! Security & Trust-Boundary Guards:
//!   - Bounded worker pool (4 threads + `sync_channel(32)` backpressure with `503 Service Unavailable`)
//!   - `panic::catch_unwind` isolation & `Mutex::clear_poison()` recovery with KV/prefix reset
//!   - Strict 16 KB combined header cap (`431`) with bounded reads & 10s overall header deadline
//!   - `Transfer-Encoding` rejected (`501`), conflicting `Content-Length` (`400`), missing POST CL (`411`)
//!   - Strict JSON `Content-Type` (`415`), CORS Origin allowlist (`403`, default disabled/no wildcard `*`)
//!   - Prefix KV + Canon cache reuse across consecutive multi-turn requests
//!   - UTF-8-safe `StopMatcher` with `max_stop_len - 1` holdback buffer & zero SSE leakage

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::kv_cache::RalphKvCache;
use crate::model::{ModelWorkspace, RalphModel, Sampler, SamplingParams};
use crate::runtime::{build_pinned_pool_with_masks, CpuTopology, ThermalController};
use crate::tokenizer::{ChatMessage, RalphTokenizer, StreamingDecoder};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const HEADER_DEADLINE_SECS: u64 = 10;
const BODY_READ_TIMEOUT_SECS: u64 = 30;
const SSE_WRITE_TIMEOUT_SECS: u64 = 5;
const WORKER_COUNT: usize = 4;
const ACCEPT_QUEUE_CAP: usize = 32;
const MAX_STOP_SEQUENCES: usize = 16;
const MAX_STOP_BYTES: usize = 64;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub threads: usize,
    pub threads_batch: usize,
    pub all_cores: bool,
    pub ctx_len: Option<usize>,
    pub max_tok_s: Option<f64>,
    pub cors_origin: Option<String>,
}

struct EngineState {
    kv: RalphKvCache,
    ws: ModelWorkspace,
    fed: Vec<u32>,
}

struct SharedServer {
    model: Arc<RalphModel>,
    tokenizer: Arc<RalphTokenizer>,
    pool: Arc<rayon::ThreadPool>,
    prefill_pool: Arc<rayon::ThreadPool>,
    engine: Arc<Mutex<EngineState>>,
    model_name: String,
    max_tok_s: Option<f64>,
    cors_origin: Option<String>,
}

#[derive(Debug, Deserialize)]
struct IncomingContentPart {
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum IncomingContent {
    Text(String),
    Parts(Vec<IncomingContentPart>),
}

impl IncomingContent {
    fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    if let Some(t) = p.text {
                        out.push_str(&t);
                    }
                }
                out
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct IncomingChatMessage {
    role: String,
    #[serde(default)]
    content: Option<IncomingContent>,
}

impl IncomingChatMessage {
    fn into_chat_message(self) -> ChatMessage {
        let role = if self.role.eq_ignore_ascii_case("developer") {
            "system".to_string()
        } else {
            self.role
        };
        ChatMessage {
            role,
            content: self.content.map(IncomingContent::into_text).unwrap_or_default(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    messages: Vec<IncomingChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopParam {
    One(String),
    Many(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Serialize)]
struct SseChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [SseChoice<'a>; 1],
}

#[derive(Serialize)]
struct SseChoice<'a> {
    index: usize,
    delta: SseDelta<'a>,
    finish_reason: Option<&'a str>,
}

#[derive(Serialize)]
struct SseDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
}

#[derive(Serialize)]
struct SseErrorEvent<'a> {
    error: SseErrorBody<'a>,
}

#[derive(Serialize)]
struct SseErrorBody<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    err_type: &'static str,
}

#[inline]
fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Holdback buffer preventing stop-string prefixes from leaking in SSE chunks or non-streaming JSON.
struct StopMatcher {
    stops: Vec<String>,
    max_stop_len: usize,
    full_text: String,
    emitted: usize,
    matched: bool,
}

impl StopMatcher {
    fn new(stops: Vec<String>) -> Self {
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            full_text: String::new(),
            emitted: 0,
            matched: false,
        }
    }

    /// Append decoded chunk `chunk` and return `(safe_emit_range, stop_matched)`.
    fn push_range(&mut self, chunk: &str) -> (Range<usize>, bool) {
        if self.matched {
            return (self.emitted..self.emitted, true);
        }
        if chunk.is_empty() {
            return (self.emitted..self.emitted, false);
        }
        let prev_len = self.full_text.len();
        self.full_text.push_str(chunk);

        if self.max_stop_len == 0 {
            let start = self.emitted;
            self.emitted = self.full_text.len();
            return (start..self.emitted, false);
        }

        let search_start = floor_char_boundary(
            &self.full_text,
            prev_len.saturating_sub(self.max_stop_len.saturating_sub(1)),
        );
        let mut earliest: Option<usize> = None;
        for st in &self.stops {
            if let Some(off) = self.full_text[search_start..].find(st.as_str()) {
                let abs = search_start + off;
                earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
            }
        }
        if let Some(hit_pos) = earliest {
            self.full_text.truncate(hit_pos);
            self.matched = true;
            let start = self.emitted.min(hit_pos);
            self.emitted = hit_pos;
            return (start..hit_pos, true);
        }

        let hold = self.max_stop_len.saturating_sub(1);
        let safe_end = floor_char_boundary(&self.full_text, self.full_text.len().saturating_sub(hold));
        if safe_end > self.emitted {
            let start = self.emitted;
            self.emitted = safe_end;
            (start..safe_end, false)
        } else {
            (self.emitted..self.emitted, false)
        }
    }

    /// Flush final decoder tail through stop matching and emit any unsent non-stop text.
    fn finish_range(&mut self, tail: &str) -> (Range<usize>, bool) {
        if self.matched {
            return (self.emitted..self.emitted, true);
        }
        let orig_emitted = self.emitted;
        if !tail.is_empty() {
            let (r, hit) = self.push_range(tail);
            if hit {
                return (orig_emitted..r.end, true);
            }
        }
        self.emitted = self.full_text.len();
        (orig_emitted..self.emitted, false)
    }

    #[inline]
    fn slice(&self, r: Range<usize>) -> &str {
        &self.full_text[r]
    }
}

/// Bind the HTTP server and return `(TcpListener, SocketAddr)` supporting both IPv4 & IPv6 (`::1`).
pub fn bind_server(cfg: &ServerConfig) -> Result<(TcpListener, SocketAddr), String> {
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))
        .map_err(|e| format!("Failed to bind {}:{}: {e}", cfg.host, cfg.port))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("Failed to read local_addr: {e}"))?;
    Ok((listener, local_addr))
}

/// Start serving forever with a bounded 4-worker pool and 32-slot queue.
pub fn serve(
    model: Arc<RalphModel>,
    tokenizer: Arc<RalphTokenizer>,
    cfg: ServerConfig,
) -> Result<(), String> {
    let (listener, local_addr) = bind_server(&cfg)?;
    let topo = CpuTopology::detect_fast();
    let masks = if cfg.all_cores {
        topo.all_core_masks()
    } else {
        topo.p_core_masks.clone()
    };
    let pool = Arc::new(
        build_pinned_pool_with_masks(cfg.threads, &masks)
            .map_err(|e| format!("Failed to build pinned thread pool: {e}"))?,
    );
    let batch_masks = if cfg.all_cores || cfg.threads_batch > topo.p_core_masks.len() {
        topo.all_core_masks()
    } else {
        topo.p_core_masks.clone()
    };
    let prefill_pool = if cfg.threads_batch == cfg.threads && batch_masks == masks {
        Arc::clone(&pool)
    } else {
        Arc::new(
            build_pinned_pool_with_masks(cfg.threads_batch, &batch_masks)
                .map_err(|e| format!("Failed to build pinned prefill pool: {e}"))?,
        )
    };
    let kv = model
        .new_kv_cache(cfg.ctx_len)
        .map_err(|e| format!("Failed to allocate KV cache: {e}"))?;
    let ws = model
        .new_workspace(&kv)
        .map_err(|e| format!("Failed to allocate workspace: {e}"))?;
    let kv_mb = (kv.kv_memory_bytes() as f64) / 1e6;
    let max_pos = kv.max_pos;

    if cfg.host != "127.0.0.1" && cfg.host != "localhost" && cfg.host != "::1" {
        eprintln!(
            "[ralph serve] WARNING: binding to non-loopback address {} (no built-in auth).",
            cfg.host
        );
    }
    println!("==============================================================================");
    println!("  Ralph Engine OpenAI-Compatible API Server");
    println!("  Model      : {} ({})", cfg.model_name, model.backend_name());
    println!(
        "  Context    : {} tokens (FP16 KV = {:.2} MB) | Threads: {} | Batch: {}",
        max_pos, kv_mb, cfg.threads, cfg.threads_batch
    );
    println!("  Base URL   : http://{}/v1", local_addr);
    println!("  Endpoints  : GET /health | GET /v1/models | POST /v1/chat/completions");
    println!("==============================================================================");

    let shared = Arc::new(SharedServer {
        model,
        tokenizer,
        pool,
        prefill_pool,
        engine: Arc::new(Mutex::new(EngineState {
            kv,
            ws,
            fed: Vec::new(),
        })),
        model_name: cfg.model_name,
        max_tok_s: cfg.max_tok_s,
        cors_origin: cfg.cors_origin,
    });

    let (tx, rx) = sync_channel::<TcpStream>(ACCEPT_QUEUE_CAP);
    let rx = Arc::new(Mutex::new(rx));
    for wid in 0..WORKER_COUNT {
        let rx_w = rx.clone();
        let sh_w = shared.clone();
        std::thread::Builder::new()
            .name(format!("ralph-http-{wid}"))
            .spawn(move || loop {
                let sock = {
                    let guard = match rx_w.lock() {
                        Ok(g) => g,
                        Err(p) => {
                            rx_w.clear_poison();
                            p.into_inner()
                        }
                    };
                    guard.recv()
                };
                match sock {
                    Ok(stream) => {
                        let _ = catch_unwind(AssertUnwindSafe(|| {
                            handle_connection(stream, &sh_w);
                        }));
                    }
                    Err(_) => break,
                }
            })
            .map_err(|e| format!("Failed to spawn HTTP worker {wid}: {e}"))?;
    }

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                if let Err(TrySendError::Full(mut s)) = tx.try_send(stream) {
                    let _ = s.set_write_timeout(Some(Duration::from_secs(2)));
                    write_error(
                        &mut s,
                        "503 Service Unavailable",
                        "server_busy",
                        "Server request queue is full; retry shortly",
                        shared.cors_origin.as_deref(),
                    );
                }
            }
            Err(e) => {
                eprintln!("[ralph serve] accept error: {e}");
            }
        }
    }
    Ok(())
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn cors_header_block(cors_origin: Option<&str>) -> String {
    if let Some(orig) = cors_origin {
        format!(
            "Access-Control-Allow-Origin: {orig}\r\n\
             Vary: Origin\r\n\
             Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
             Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        )
    } else {
        String::new()
    }
}

fn write_json_response(
    stream: &mut TcpStream,
    status: &str,
    body: &str,
    cors_origin: Option<&str>,
) {
    let cors_hdrs = cors_header_block(cors_origin);
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         {cors_hdrs}\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_error(
    stream: &mut TcpStream,
    status: &str,
    err_type: &str,
    msg: &str,
    cors_origin: Option<&str>,
) {
    let body = serde_json::json!({
        "error": {
            "message": msg,
            "type": err_type
        }
    })
    .to_string();
    write_json_response(stream, status, &body, cors_origin);
    // Half-close write side and drain unread request body (up to 64 KB) so Windows
    // does not emit a TCP RST (WinError 10054) before clients read 413/415 responses.
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut drain_buf = [0u8; 4096];
    let mut drained = 0usize;
    while drained < 64 * 1024 {
        match stream.read(&mut drain_buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
}

enum HeaderReadErr {
    ClosedOrTimeout,
    TooLarge,
}

fn read_line_bounded(
    reader: &mut BufReader<&TcpStream>,
    line: &mut Vec<u8>,
    remaining_budget: usize,
    deadline: Instant,
) -> Result<bool, HeaderReadErr> {
    line.clear();
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(HeaderReadErr::ClosedOrTimeout);
        }
        let _ = reader.get_ref().set_read_timeout(Some(rem));
        let avail = match reader.fill_buf() {
            Ok([]) => return Ok(!line.is_empty()),
            Ok(buf) => buf,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(HeaderReadErr::ClosedOrTimeout),
        };
        let cap_left = remaining_budget.saturating_sub(line.len());
        let search_len = avail.len().min(cap_left);
        if let Some(nl_pos) = avail[..search_len].iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            line.extend_from_slice(&avail[..take]);
            reader.consume(take);
            return Ok(true);
        }
        if avail.len() > cap_left {
            return Err(HeaderReadErr::TooLarge);
        }
        line.extend_from_slice(avail);
        let consumed = avail.len();
        reader.consume(consumed);
        if line.len() >= remaining_budget {
            return Err(HeaderReadErr::TooLarge);
        }
    }
}

fn send_sse_chunk(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    chunk: &SseChunk<'_>,
) -> std::io::Result<()> {
    buf.clear();
    buf.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut *buf, chunk).map_err(std::io::Error::other)?;
    buf.extend_from_slice(b"\n\n");
    stream.write_all(buf)
}

fn send_sse_error_and_done(stream: &mut TcpStream, buf: &mut Vec<u8>, msg: &str) {
    buf.clear();
    buf.extend_from_slice(b"data: ");
    let ev = SseErrorEvent {
        error: SseErrorBody {
            message: msg,
            err_type: "server_error",
        },
    };
    if serde_json::to_writer(&mut *buf, &ev).is_ok() {
        buf.extend_from_slice(b"\n\ndata: [DONE]\n\n");
        let _ = stream.write_all(buf);
        let _ = stream.flush();
    }
}

fn handle_connection(mut stream: TcpStream, sh: &SharedServer) {
    let cors = sh.cors_origin.as_deref();
    let _ = stream.set_read_timeout(Some(Duration::from_secs(HEADER_DEADLINE_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let mut reader = BufReader::new(&stream);
    let header_deadline = Instant::now() + Duration::from_secs(HEADER_DEADLINE_SECS);
    let mut remaining_hdr = MAX_HEADER_BYTES;
    let mut line_buf = Vec::with_capacity(512);

    // 1. Bounded request line + header reading with overall 10s deadline
    match read_line_bounded(&mut reader, &mut line_buf, remaining_hdr, header_deadline) {
        Ok(true) => {}
        Ok(false) | Err(HeaderReadErr::ClosedOrTimeout) => return,
        Err(HeaderReadErr::TooLarge) => {
            drop(reader);
            write_error(
                &mut stream,
                "431 Request Header Fields Too Large",
                "invalid_request_error",
                "Request line exceeds 16 KB header limit",
                cors,
            );
            return;
        }
    }
    remaining_hdr = remaining_hdr.saturating_sub(line_buf.len());
    let Ok(req_line_str) = std::str::from_utf8(&line_buf) else {
        drop(reader);
        write_error(
            &mut stream,
            "400 Bad Request",
            "invalid_request_error",
            "Non-UTF8 request line",
            cors,
        );
        return;
    };
    let req_parts: Vec<&str> = req_line_str.split_whitespace().collect();
    if req_parts.len() != 3 || !req_parts[2].starts_with("HTTP/") {
        drop(reader);
        write_error(
            &mut stream,
            "400 Bad Request",
            "invalid_request_error",
            "Malformed HTTP request line",
            cors,
        );
        return;
    }
    let method = req_parts[0].to_string();
    let path = req_parts[1]
        .split('?')
        .next()
        .unwrap_or(req_parts[1])
        .to_string();

    let mut content_length: Option<usize> = None;
    let mut has_transfer_encoding = false;
    let mut has_expect_100 = false;
    let mut req_origin: Option<String> = None;
    let mut content_type: Option<String> = None;

    loop {
        match read_line_bounded(&mut reader, &mut line_buf, remaining_hdr, header_deadline) {
            Ok(false) => {
                drop(reader);
                write_error(
                    &mut stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    "Truncated HTTP headers",
                    cors,
                );
                return;
            }
            Err(HeaderReadErr::ClosedOrTimeout) => return,
            Err(HeaderReadErr::TooLarge) => {
                drop(reader);
                write_error(
                    &mut stream,
                    "431 Request Header Fields Too Large",
                    "invalid_request_error",
                    "Headers exceed 16 KB limit",
                    cors,
                );
                return;
            }
            Ok(true) => {}
        }
        remaining_hdr = remaining_hdr.saturating_sub(line_buf.len());
        if line_buf == b"\r\n" || line_buf == b"\n" {
            break;
        }
        let Ok(line) = std::str::from_utf8(&line_buf) else {
            drop(reader);
            write_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                "Non-UTF8 header",
                cors,
            );
            return;
        };
        let Some((k, v)) = line.split_once(':') else {
            drop(reader);
            write_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                "Malformed HTTP header",
                cors,
            );
            return;
        };
        let key = k.trim();
        let val = v.trim();
        if key.eq_ignore_ascii_case("transfer-encoding") {
            has_transfer_encoding = true;
        } else if key.eq_ignore_ascii_case("content-length") {
            let Ok(parsed_cl) = val.parse::<usize>() else {
                drop(reader);
                write_error(
                    &mut stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    "Invalid Content-Length",
                    cors,
                );
                return;
            };
            if let Some(prev) = content_length {
                if prev != parsed_cl {
                    drop(reader);
                    write_error(
                        &mut stream,
                        "400 Bad Request",
                        "invalid_request_error",
                        "Conflicting duplicate Content-Length headers",
                        cors,
                    );
                    return;
                }
            }
            content_length = Some(parsed_cl);
        } else if key.eq_ignore_ascii_case("origin") {
            req_origin = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("content-type") {
            content_type = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("expect") && val.eq_ignore_ascii_case("100-continue") {
            has_expect_100 = true;
        }
    }

    // 2. Framing, CORS, Content-Type & Route checks
    if has_transfer_encoding {
        drop(reader);
        write_error(
            &mut stream,
            "501 Not Implemented",
            "invalid_request_error",
            "Transfer-Encoding is not supported",
            cors,
        );
        return;
    }

    if let Some(ref orig) = req_origin {
        if Some(orig.as_str()) != cors {
            drop(reader);
            write_error(
                &mut stream,
                "403 Forbidden",
                "forbidden",
                "Origin rejected by CORS policy",
                cors,
            );
            return;
        }
    }

    if let Some(cl) = content_length {
        if cl > MAX_BODY_BYTES {
            drop(reader);
            write_error(
                &mut stream,
                "413 Payload Too Large",
                "invalid_request_error",
                "Request body exceeds 4 MB limit",
                cors,
            );
            return;
        }
    }

    if method == "OPTIONS" {
        drop(reader);
        let cors_hdrs = cors_header_block(cors);
        let resp = format!(
            "HTTP/1.1 204 No Content\r\n\
             {cors_hdrs}\
             Content-Length: 0\r\n\
             Connection: close\r\n\r\n"
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        return;
    }

    if method == "GET" && path == "/health" {
        drop(reader);
        let body = serde_json::json!({
            "status": "ok",
            "model": sh.model_name,
            "backend": sh.model.backend_name(),
        })
        .to_string();
        write_json_response(&mut stream, "200 OK", &body, cors);
        return;
    }

    if method == "GET" && path == "/v1/models" {
        drop(reader);
        let body = serde_json::json!({
            "object": "list",
            "data": [{
                "id": sh.model_name,
                "object": "model",
                "created": unix_secs(),
                "owned_by": "ralph-ai"
            }]
        })
        .to_string();
        write_json_response(&mut stream, "200 OK", &body, cors);
        return;
    }

    if path != "/v1/chat/completions" {
        drop(reader);
        write_error(&mut stream, "404 Not Found", "not_found_error", "Unknown endpoint", cors);
        return;
    }
    if method != "POST" {
        drop(reader);
        write_error(&mut stream, "405 Method Not Allowed", "invalid_request_error", "Use POST", cors);
        return;
    }

    let ct_ok = content_type.as_deref().is_some_and(|ct| {
        ct.split(';')
            .next()
            .unwrap_or("")
            .trim()
            .eq_ignore_ascii_case("application/json")
    });
    if !ct_ok {
        drop(reader);
        write_error(
            &mut stream,
            "415 Unsupported Media Type",
            "invalid_request_error",
            "Content-Type must be application/json",
            cors,
        );
        return;
    }

    let Some(cl) = content_length else {
        drop(reader);
        write_error(
            &mut stream,
            "411 Length Required",
            "invalid_request_error",
            "POST requires Content-Length header",
            cors,
        );
        return;
    };

    if has_expect_100 {
        let mut sref: &TcpStream = reader.get_ref();
        if sref.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
            return;
        }
        let _ = sref.flush();
    }

    let _ = reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_secs(BODY_READ_TIMEOUT_SECS)));
    let mut body_buf = vec![0u8; cl];
    if cl > 0 && reader.read_exact(&mut body_buf).is_err() {
        drop(reader);
        write_error(
            &mut stream,
            "400 Bad Request",
            "invalid_request_error",
            "Incomplete request body",
            cors,
        );
        return;
    }
    drop(reader);

    // 3. Parse JSON & validate request fields BEFORE locking the engine mutex
    let req: ChatCompletionRequest = match serde_json::from_slice(&body_buf) {
        Ok(r) => r,
        Err(e) => {
            write_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                &format!("Invalid JSON body: {e}"),
                cors,
            );
            return;
        }
    };
    if req.messages.is_empty() {
        write_error(
            &mut stream,
            "400 Bad Request",
            "invalid_request_error",
            "'messages' must be non-empty",
            cors,
        );
        return;
    }

    let chat_messages: Vec<ChatMessage> = req
        .messages
        .into_iter()
        .map(IncomingChatMessage::into_chat_message)
        .collect();
    let prompt_tokens = match sh.tokenizer.encode_chatml(&chat_messages, true) {
        Ok(t) => t,
        Err(e) => {
            write_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                &format!("Invalid chat messages: {e}"),
                cors,
            );
            return;
        }
    };
    if prompt_tokens.is_empty() {
        write_error(
            &mut stream,
            "400 Bad Request",
            "invalid_request_error",
            "Encoded prompt is empty",
            cors,
        );
        return;
    }

    let stop_strings: Vec<String> = req
        .stop
        .map(StopParam::into_vec)
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    if stop_strings.len() > MAX_STOP_SEQUENCES {
        write_error(
            &mut stream,
            "400 Bad Request",
            "invalid_request_error",
            &format!("At most {MAX_STOP_SEQUENCES} stop sequences are allowed"),
            cors,
        );
        return;
    }
    for s in &stop_strings {
        if s.len() > MAX_STOP_BYTES {
            write_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                &format!("Each stop sequence must be 1..={MAX_STOP_BYTES} bytes"),
                cors,
            );
            return;
        }
    }

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(0.9),
        top_k: req.top_k.unwrap_or(40),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed.unwrap_or_else(unix_secs),
    };
    let mut sampler = match Sampler::new(sampling) {
        Ok(s) => s,
        Err(e) => {
            write_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                &e.to_string(),
                cors,
            );
            return;
        }
    };

    // 4. Acquire engine lock (recovering cleanly from poison with KV/prefix reset)
    let mut guard = sh.engine.lock().unwrap_or_else(|p| {
        sh.engine.clear_poison();
        let mut g = p.into_inner();
        g.kv.reset();
        g.fed.clear();
        g
    });

    let req_max_tokens = req.max_tokens.or(req.max_completion_tokens);
    let max_pos = guard.kv.max_pos;
    if let Some(mt) = req_max_tokens {
        if mt == 0 || mt > max_pos {
            drop(guard);
            write_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                &format!("max_tokens={mt} must be in 1..={max_pos}"),
                cors,
            );
            return;
        }
    }
    let prompt_len = prompt_tokens.len();
    if prompt_len >= max_pos {
        drop(guard);
        write_error(
            &mut stream,
            "400 Bad Request",
            "invalid_request_error",
            &format!("Prompt length {prompt_len} >= max context {max_pos}"),
            cors,
        );
        return;
    }
    let max_new = req_max_tokens
        .unwrap_or(256)
        .min(max_pos - prompt_len);
    let stream_mode = req.stream.unwrap_or(false);

    // 5. Prefix KV + Canon reuse when prompt_tokens strictly extends currently loaded state
    let state: &mut EngineState = &mut guard;
    let can_reuse = !state.fed.is_empty()
        && state.kv.seq_len == state.fed.len()
        && prompt_len > state.fed.len()
        && prompt_tokens.starts_with(&state.fed);

    let prefill_slice = if can_reuse {
        &prompt_tokens[state.fed.len()..]
    } else {
        state.kv.reset();
        state.fed.clear();
        prompt_tokens.as_slice()
    };

    let t_pre = Instant::now();
    let pre_res = sh
        .prefill_pool
        .install(|| sh.model.prefill(prefill_slice, &mut state.kv, &mut state.ws));
    let pre_stats = match pre_res {
        Ok(st) => {
            state.fed.extend_from_slice(prefill_slice);
            st
        }
        Err(e) => {
            state.kv.reset();
            state.fed.clear();
            drop(guard);
            write_error(
                &mut stream,
                "500 Internal Server Error",
                "server_error",
                &e.to_string(),
                cors,
            );
            return;
        }
    };
    let pre_sec = t_pre.elapsed().as_secs_f64().max(1e-6);
    let prefill_tok_s = (prefill_slice.len() as f64) / pre_sec;

    let req_id = format!(
        "chatcmpl-{}-{}",
        unix_nanos(),
        REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_secs();

    let mut sse_buf = Vec::with_capacity(512);
    if stream_mode {
        let _ = stream.set_write_timeout(Some(Duration::from_secs(SSE_WRITE_TIMEOUT_SECS)));
        let cors_hdrs = cors_header_block(cors);
        let sse_hdr = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream\r\n\
             Cache-Control: no-cache\r\n\
             {cors_hdrs}\
             Connection: close\r\n\r\n"
        );
        if stream.write_all(sse_hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
    }

    let eos_id = sh.model.metadata().eos_token_id;
    let im_end = sh.tokenizer.im_end_id;
    let eot = sh.tokenizer.endoftext_id;

    let mut decoder = StreamingDecoder::new(&sh.tokenizer, true);
    let mut matcher = StopMatcher::new(stop_strings);
    let mut thermal = ThermalController::new(sh.max_tok_s);
    let mut history = prompt_tokens; // moved cleanly without clone
    let mut dec_piece = String::with_capacity(64);
    let mut gen_count = 0usize;
    let mut decode_steps = 0usize;
    let mut finish_reason = "length";
    let mut sent_role = false;
    let mut dec_active = pre_stats.active_ffn_rows;
    let mut dec_total = pre_stats.total_ffn_rows;
    let mut t_dec_steps_start: Option<Instant> = None;

    for step in 0..max_new {
        thermal.begin_token();
        let t_tok = Instant::now();

        let next_tok = match sampler.sample(&mut state.ws.logits, &history) {
            Ok(t) => t,
            Err(e) => {
                state.kv.reset();
                state.fed.clear();
                drop(guard);
                if stream_mode {
                    send_sse_error_and_done(&mut stream, &mut sse_buf, &e.to_string());
                } else {
                    write_error(
                        &mut stream,
                        "500 Internal Server Error",
                        "server_error",
                        &e.to_string(),
                        cors,
                    );
                }
                return;
            }
        };

        if next_tok == eos_id || Some(next_tok) == im_end || Some(next_tok) == eot {
            finish_reason = "stop";
            break;
        }

        gen_count += 1;
        history.push(next_tok);
        dec_piece.clear();
        decoder.push_into(next_tok, &mut dec_piece);

        let (emit_r, hit_stop) = matcher.push_range(&dec_piece);
        let safe_chunk = matcher.slice(emit_r);
        if stream_mode && (!safe_chunk.is_empty() || !sent_role) {
            let chunk = SseChunk {
                id: &req_id,
                object: "chat.completion.chunk",
                created,
                model: &sh.model_name,
                choices: [SseChoice {
                    index: 0,
                    delta: SseDelta {
                        role: if !sent_role {
                            sent_role = true;
                            Some("assistant")
                        } else {
                            None
                        },
                        content: if safe_chunk.is_empty() {
                            None
                        } else {
                            Some(safe_chunk)
                        },
                    },
                    finish_reason: None,
                }],
            };
            if send_sse_chunk(&mut stream, &mut sse_buf, &chunk).is_err() || stream.flush().is_err() {
                return;
            }
        }

        if hit_stop {
            finish_reason = "stop";
            break;
        }

        if step + 1 < max_new {
            if t_dec_steps_start.is_none() {
                t_dec_steps_start = Some(Instant::now());
            }
            let f_res = sh.pool.install(|| {
                sh.model
                    .forward_token(next_tok, &mut state.kv, &mut state.ws, true)
            });
            match f_res {
                Ok(st) => {
                    state.fed.push(next_tok);
                    decode_steps += 1;
                    dec_active += st.active_ffn_rows;
                    dec_total += st.total_ffn_rows;
                }
                Err(e) => {
                    state.kv.reset();
                    state.fed.clear();
                    drop(guard);
                    if stream_mode {
                        send_sse_error_and_done(&mut stream, &mut sse_buf, &e.to_string());
                    } else {
                        write_error(
                            &mut stream,
                            "500 Internal Server Error",
                            "server_error",
                            &e.to_string(),
                            cors,
                        );
                    }
                    return;
                }
            }
        }

        let _ = thermal.end_token(t_tok.elapsed().as_secs_f64() * 1000.0);
    }
    drop(guard); // Release engine Mutex before final UTF-8/stop flush & network I/O

    let tail = decoder.finish();
    let (flush_r, flush_hit) = matcher.finish_range(&tail);
    if flush_hit {
        finish_reason = "stop";
    }
    let flush_chunk = matcher.slice(flush_r);

    if stream_mode {
        if !flush_chunk.is_empty() {
            let chunk = SseChunk {
                id: &req_id,
                object: "chat.completion.chunk",
                created,
                model: &sh.model_name,
                choices: [SseChoice {
                    index: 0,
                    delta: SseDelta {
                        role: if !sent_role {
                            sent_role = true;
                            Some("assistant")
                        } else {
                            None
                        },
                        content: Some(flush_chunk),
                    },
                    finish_reason: None,
                }],
            };
            if send_sse_chunk(&mut stream, &mut sse_buf, &chunk).is_err() {
                return;
            }
        }
        let done_chunk = SseChunk {
            id: &req_id,
            object: "chat.completion.chunk",
            created,
            model: &sh.model_name,
            choices: [SseChoice {
                index: 0,
                delta: SseDelta {
                    role: if !sent_role {
                        Some("assistant")
                    } else {
                        None
                    },
                    content: None,
                },
                finish_reason: Some(finish_reason),
            }],
        };
        if send_sse_chunk(&mut stream, &mut sse_buf, &done_chunk).is_ok() {
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
        }
    } else {
        let decode_tok_s = match t_dec_steps_start {
            Some(t0) if decode_steps > 0 => {
                (decode_steps as f64) / t0.elapsed().as_secs_f64().max(1e-6)
            }
            _ => 0.0,
        };
        let active_pct = if dec_total == 0 {
            0.0
        } else {
            100.0 * (dec_active as f64) / (dec_total as f64)
        };
        let body = serde_json::json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": sh.model_name,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": matcher.full_text
                },
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": gen_count,
                "total_tokens": prompt_len + gen_count
            },
            "ralph_timings": {
                "prefill_tok_s": prefill_tok_s,
                "decode_tok_s": decode_tok_s,
                "ffn_active_pct": active_pct
            }
        })
        .to_string();
        write_json_response(&mut stream, "200 OK", &body, cors);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::RalphFile;

    fn http_request(addr: SocketAddr, raw_req: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        resp
    }

    fn test_tokenizer_json() -> String {
        let mut b2c = ['\0'; 256];
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1u8..=0xACu8)
            .chain(0xAEu8..=0xFFu8)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        for (b, c) in bs.into_iter().zip(cs) {
            b2c[b as usize] = char::from_u32(c).unwrap();
        }
        let mut vocab = serde_json::Map::new();
        vocab.insert("<|endoftext|>".into(), serde_json::json!(0));
        vocab.insert("<|im_start|>".into(), serde_json::json!(1));
        vocab.insert("<|im_end|>".into(), serde_json::json!(2));
        for b in 0u8..=255u8 {
            vocab.insert(b2c[b as usize].to_string(), serde_json::json!(3 + b as u32));
        }
        serde_json::json!({
            "version": "1.0",
            "normalizer": null,
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": true},
                {"id": 1, "content": "<|im_start|>", "special": true},
                {"id": 2, "content": "<|im_end|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        })
        .to_string()
    }

    #[test]
    fn test_stop_matcher_split_mid_token_and_finish() {
        // Split across tokens
        let mut m1 = StopMatcher::new(vec!["</stop>".into()]);
        let mut emitted = String::new();
        let (r, hit) = m1.push_range("Hello</");
        assert!(!hit);
        emitted.push_str(m1.slice(r));
        let (r, hit) = m1.push_range("st");
        assert!(!hit);
        emitted.push_str(m1.slice(r));
        let (r, hit) = m1.push_range("op>tail");
        assert!(hit);
        emitted.push_str(m1.slice(r));
        let (rf, _) = m1.finish_range("more");
        emitted.push_str(m1.slice(rf));
        assert_eq!(emitted, "Hello");
        assert_eq!(m1.full_text, "Hello");

        // Embedded mid-token
        let mut m2 = StopMatcher::new(vec!["END".into()]);
        let (r, hit) = m2.push_range("alphaENDomega");
        assert!(hit);
        assert_eq!(m2.slice(r), "alpha");

        // Triggered on finish()
        let mut m3 = StopMatcher::new(vec!["🚀!".into()]);
        let (r, hit) = m3.push_range("go 🚀");
        assert!(!hit);
        let mut out3 = m3.slice(r).to_string();
        let (rf, hit3) = m3.finish_range("!");
        assert!(hit3);
        out3.push_str(m3.slice(rf));
        assert_eq!(out3, "go ");
    }

    #[test]
    fn test_openai_server_endpoints_streaming_and_security_guards() {
        // Use max_pos=512 (synthetic file has vocab=64) so a full tokenizer fits in tests
        let bytes = crate::model::tests::build_mini_ralph_bytes_cfg("reglu2", 4, 64, 4);
        let rf = RalphFile::from_bytes(bytes).unwrap();
        let model = Arc::new(RalphModel::from_file(rf).unwrap());
        let mut tok_val: serde_json::Value = serde_json::from_str(&test_tokenizer_json()).unwrap();
        // Verify full 259-id tokenizer loads cleanly and only use IDs < 64 via test?
        // The mini model has vocab=64 while `test_tokenizer_json` has 259 entries; IDs 0..63 map to
        // bytes 33..93, so tokens are restricted to that range.
        let _ = &mut tok_val;
        // Remap lowercase letters + newline/space into IDs 3..24 so prompt tokens are guaranteed < 64:
        let mut small_vocab = serde_json::Map::new();
        small_vocab.insert("<|endoftext|>".into(), serde_json::json!(0));
        small_vocab.insert("<|im_start|>".into(), serde_json::json!(1));
        small_vocab.insert("<|im_end|>".into(), serde_json::json!(2));
        // Put newline(0x0A -> '\u{010A}'), space(0x20 -> '\u{0120}'), and letters in 3..63:
        let (b2c, _) = crate::tokenizer::build_gpt2_byte_tables();
        let mut id = 3u32;
        for b in *b"\n useraitnho" {
            small_vocab.insert(b2c[b as usize].to_string(), serde_json::json!(id));
            id += 1;
        }
        for b in 0u8..=255u8 {
            let s = b2c[b as usize].to_string();
            if !small_vocab.contains_key(&s) {
                small_vocab.insert(s, serde_json::json!(id));
                id += 1;
            }
        }
        tok_val["model"]["vocab"] = serde_json::Value::Object(small_vocab);
        let tok = Arc::new(RalphTokenizer::from_json_str(&tok_val.to_string()).unwrap());

        let cfg = ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            model_name: "ralph-test".into(),
            threads: 1,
            threads_batch: 1,
            all_cores: false,
            ctx_len: Some(64),
            max_tok_s: None,
            cors_origin: Some("http://localhost:3000".into()),
        };
        let (listener, addr) = bind_server(&cfg).unwrap();
        let pool = Arc::new(build_pinned_pool_with_masks(1, &[1]).unwrap());
        let prefill_pool = Arc::clone(&pool);
        let kv = model.new_kv_cache(cfg.ctx_len).unwrap();
        let ws = model.new_workspace(&kv).unwrap();
        let shared = Arc::new(SharedServer {
            model,
            tokenizer: tok,
            pool,
            prefill_pool,
            engine: Arc::new(Mutex::new(EngineState {
                kv,
                ws,
                fed: Vec::new(),
            })),
            model_name: cfg.model_name,
            max_tok_s: None,
            cors_origin: cfg.cors_origin,
        });

        let sh_bg = shared.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                handle_connection(stream, &sh_bg);
            }
        });

        // 1. GET /health
        let r_health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r_health.starts_with("HTTP/1.1 200 OK"), "health={r_health}");
        assert!(r_health.contains("Access-Control-Allow-Origin: http://localhost:3000"));
        assert!(!r_health.contains("Access-Control-Allow-Origin: *"));

        // 2. GET /v1/models
        let r_models = http_request(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r_models.starts_with("HTTP/1.1 200 OK"));
        assert!(r_models.contains("\"id\":\"ralph-test\""));

        // 3. POST /v1/chat/completions (non-streaming cold)
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0.0,"stream":false}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let r_chat = http_request(addr, &req);
        assert!(r_chat.starts_with("HTTP/1.1 200 OK"), "chat={r_chat}");
        assert!(r_chat.contains("\"chat.completion\""));

        // 4. Prefix reuse: identical greedy chat after extending turn produces same completion as cold
        let body_ext = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"oo"},{"role":"user","content":"ho"}],"max_tokens":2,"temperature":0.0,"stream":false}"#;
        let req_ext = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body_ext.len(),
            body_ext
        );
        let r_ext1 = http_request(addr, &req_ext);
        assert!(r_ext1.starts_with("HTTP/1.1 200 OK"), "ext1={r_ext1}");
        // Force reset via different prefix and run cold comparison:
        {
            let mut g = shared.engine.lock().unwrap();
            g.kv.reset();
            g.fed.clear();
        }
        let r_ext_cold = http_request(addr, &req_ext);
        let ext1_content: serde_json::Value = serde_json::from_str(r_ext1.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let ext2_content: serde_json::Value = serde_json::from_str(r_ext_cold.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(ext1_content["choices"][0]["message"]["content"], ext2_content["choices"][0]["message"]["content"]);

        // 5. POST /v1/chat/completions (SSE streaming with first role chunk)
        let sbody = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0.0,"stream":true}"#;
        let sreq = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sbody.len(),
            sbody
        );
        let r_sse = http_request(addr, &sreq);
        assert!(r_sse.starts_with("HTTP/1.1 200 OK"), "sse={r_sse}");
        assert!(r_sse.contains("text/event-stream"));
        assert!(r_sse.contains("\"role\":\"assistant\""));
        assert!(r_sse.contains("data: [DONE]"));

        // 6. 413 Payload Too Large (> 4 MB Content-Length rejected before allocation)
        let r_big = http_request(
            addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 99999999\r\n\r\n",
        );
        assert!(r_big.starts_with("HTTP/1.1 413"), "big={r_big}");

        // 7. 400 Bad Request on malformed JSON
        let bad = "{not-json";
        let r_bad = http_request(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                bad.len(),
                bad
            ),
        );
        assert!(r_bad.starts_with("HTTP/1.1 400"), "bad={r_bad}");

        // 8. 431 on 1 MB header line without '\n' (bounded memory)
        let giant_hdr = format!("GET /health HTTP/1.1\r\nX-Pad: {}", "A".repeat(32 * 1024));
        let r_431 = http_request(addr, &giant_hdr);
        assert!(r_431.starts_with("HTTP/1.1 431"), "hdr_overflow={r_431}");

        // 9. 501 Transfer-Encoding
        let r_501 = http_request(
            addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        );
        assert!(r_501.starts_with("HTTP/1.1 501"), "te={r_501}");

        // 10. 400 Conflicting Content-Length
        let r_dup = http_request(
            addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nContent-Length: 9\r\n\r\n",
        );
        assert!(r_dup.starts_with("HTTP/1.1 400"), "dup_cl={r_dup}");

        // 11. 403 Origin mismatch
        let r_403 = http_request(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n\r\n",
        );
        assert!(r_403.starts_with("HTTP/1.1 403"), "origin={r_403}");

        // 12. 415 Unsupported Media Type (non-JSON Content-Type)
        let r_415 = http_request(
            addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(r_415.starts_with("HTTP/1.1 415"), "ct={r_415}");
    }
}
