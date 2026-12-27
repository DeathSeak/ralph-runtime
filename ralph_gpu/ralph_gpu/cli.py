"""
cli.py — Command-line runner, live GPU benchmark (`bench`), interactive chat (`run`), and
OpenAI-compatible HTTP/1.1 + SSE server (`serve`) for `ralph_gpu`.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import socket
import socketserver
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import torch

from . import triton_gemm
from .loader import VerifyMode
from .model import ForwardStats, RalphGpuModel, SamplingParams, sample_next_token

_MAX_HEADER_BYTES = 16 * 1024
_MAX_BODY_BYTES = 4 * 1024 * 1024
_HEADER_TIMEOUT_SECS = 10.0
_SOCKET_TIMEOUT_SECS = 15.0
_MAX_CONCURRENT_REQUESTS = 4

# Approximate GDDR6 peak bandwidth lookup for clean utilization reporting
_GPU_PEAK_GBPS: List[Tuple[str, float]] = [
    ("RTX 4050", 192.0),
    ("T4", 320.0),
    ("A100", 1935.0),
    ("H100", 3350.0),
    ("RTX 4090", 1008.0),
    ("RTX 4060", 272.0),
]


def _estimate_peak_gbps(gpu_name: str) -> Optional[float]:
    upper = gpu_name.upper()
    for tag, bw in _GPU_PEAK_GBPS:
        if tag.upper() in upper:
            return bw
    return None


def _pack_temp_p2b(out_dir: Path, seed: int = 42) -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    fmt_dir = repo_root / "kernels" / "format"
    if str(fmt_dir) not in sys.path:
        sys.path.insert(0, str(fmt_dir))
    from pack_ralph import pack_synthetic

    out_path = out_dir / "ralph_p2b_synth.ralph"
    pack_synthetic(out_path, seed=seed, verify=False)
    return out_path


def _decode_bytes_per_token(model: RalphGpuModel, active_ffn_pct: float) -> float:
    """Exact theoretical decode DRAM bytes read/token (weights + KV)."""
    w = model.weights
    meta = model.meta
    H = meta.hidden_size
    I = meta.intermediate_size
    L = meta.num_hidden_layers
    nq = meta.num_attention_heads
    nkv = meta.num_key_value_heads
    hd = meta.head_dim
    Q = nq * hd
    KV = nkv * hd
    qkog_dim = Q + KV + (Q if meta.use_oga else 0)

    # Layer 2-bit weight bytes (Q2_ARM10 + Q2_ARM7_M8 + Q2_ARM10_SPARSE_ROW / G256)
    fixed_layer_bytes = 0
    up_bytes = 0
    for lw in w.layers:
        fixed_layer_bytes += lw.qkog.nbytes() + lw.v.nbytes() + lw.o.nbytes() + lw.gate.nbytes() + lw.down.nbytes()
        if lw.up_g256 is not None:
            fixed_layer_bytes += lw.up_g256.nbytes()
        elif lw.up is not None:
            up_bytes += lw.up.nbytes()
    # Add active portion of W_up + gate scales + lm_head Q8_0 (untied if present)
    active_frac = max(0.0, min(1.0, active_ffn_pct / 100.0))
    body_bytes = float(fixed_layer_bytes) + active_frac * float(up_bytes)
    head_t = w.lm_head if w.lm_head is not None else w.embed_tokens
    lm_head_bytes = float(head_t.nbytes())
    # Active KV read bytes: cap SWA layers at swa_window_size and global layers at seq_len
    avg_len = max(1, model.kv.seq_len // 2)
    kv_bytes_per_head_tok = (hd + 2) if model.kv.kv_dtype == "q8" else (2 * hd)
    kv_read_bytes = 0.0
    for cap in model.kv.capacities:
        kv_read_bytes += float(min(avg_len, cap) * nkv * kv_bytes_per_head_tok * 2)
    return body_bytes + lm_head_bytes + kv_read_bytes


class ChatTokenizer:
    """Thin wrapper over HuggingFace `tokenizers` enforcing injection-safe ChatML."""

    def __init__(self, tokenizer_json: Path) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json))
        self.vocab_size = self.tok.get_vocab_size()
        self.eos_id = self.tok.token_to_id("<|im_end|>")
        if self.eos_id is None:
            self.eos_id = self.tok.token_to_id("<|endoftext|>")
        self.im_start_id = self.tok.token_to_id("<|im_start|>")
        self.im_end_id = self.tok.token_to_id("<|im_end|>")

        # Collect all AddedVocabulary / special token literals so untrusted text cannot trigger them
        added_strs: List[str] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
        self._protected_ids: set[int] = set()
        for tok_id, added_tok in self.tok.get_added_tokens_decoder().items():
            content = getattr(added_tok, "content", "")
            if content:
                added_strs.append(content)
            if getattr(added_tok, "special", False) or content in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
                self._protected_ids.add(int(tok_id))
        for special_str in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
            sid = self.tok.token_to_id(special_str)
            if sid is not None:
                self._protected_ids.add(int(sid))
        uniq_strs = sorted({s for s in added_strs if s}, key=len, reverse=True)
        self._added_re = re.compile("|".join(re.escape(s) for s in uniq_strs)) if uniq_strs else None
        self.nl_ids = list(self.tok.encode("\n", add_special_tokens=False).ids)

    def _encode_raw(self, text: str) -> List[int]:
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def encode_untrusted(self, text: str) -> List[int]:
        """Encode untrusted user/system/assistant content without ever emitting special control IDs."""
        if not text:
            return []
        if self._added_re is None:
            ids = self._encode_raw(text)
        else:
            ids = []
            last = 0
            for m in self._added_re.finditer(text):
                if m.start() > last:
                    ids.extend(self._encode_raw(text[last : m.start()]))
                tok_str = m.group(0)
                if len(tok_str) > 1:
                    # Split added literal in half so AddedVocabulary trie cannot match it atomically
                    mid = len(tok_str) // 2
                    ids.extend(self._encode_raw(tok_str[:mid]))
                    ids.extend(self._encode_raw(tok_str[mid:]))
                last = m.end()
            if last < len(text):
                ids.extend(self._encode_raw(text[last:]))
        if self._protected_ids:
            ids = [t for t in ids if t not in self._protected_ids]
        return ids

    def encode(self, text: str) -> List[int]:
        return self.encode_untrusted(text)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)

    @staticmethod
    def _extract_message_text(raw_content: Any) -> str:
        """Accept OpenAI string, null, or content-parts array (`[{'type':'text','text':'...'}]`)."""
        if raw_content is None:
            return ""
        if isinstance(raw_content, str):
            return raw_content
        if isinstance(raw_content, list):
            parts: List[str] = []
            for item in raw_content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        return str(raw_content)

    def encode_chatml(self, messages: Sequence[Dict[str, Any]], add_generation_prompt: bool = True) -> List[int]:
        out: List[int] = []
        allowed_roles = {"system", "user", "assistant"}
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            if role == "developer":
                role = "system"
            elif role not in allowed_roles:
                role = "user"
            content = self._extract_message_text(msg.get("content"))
            if self.im_start_id is not None and self.im_end_id is not None:
                out.append(int(self.im_start_id))
                out.extend(self._encode_raw(role + "\n"))
                out.extend(self.encode_untrusted(content))
                out.append(int(self.im_end_id))
                out.extend(self.nl_ids)
            else:
                out.extend(self.encode_untrusted(f"{role}: {content}\n"))
        if add_generation_prompt:
            if self.im_start_id is not None:
                out.append(int(self.im_start_id))
                out.extend(self._encode_raw("assistant\n"))
            else:
                out.extend(self._encode_raw("assistant: "))
        return out


def cmd_bench(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for ralph_gpu bench")
    dev = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(dev)

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if args.synthetic_p2b:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="ralph_gpu_bench_")
            print(f"[bench] Packing synthetic 506.14M-parameter .ralph into temp dir...", flush=True)
            model_path = _pack_temp_p2b(Path(tmp_ctx.name), seed=42)
        else:
            if args.model is None:
                raise ValueError("Pass --model <path.ralph> or --synthetic-p2b")
            model_path = Path(args.model)

        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        model = RalphGpuModel.from_file(
            model_path,
            device=dev,
            verify=VerifyMode.FAST_LOCAL if args.fast_open else VerifyMode.STRICT,
            max_pos_override=args.ctx_len,
            use_cuda_graph=True,
            fp16_act=args.fp16_act,
            cpu_embed=args.cpu_embed,
            kv_dtype=args.kv_dtype,
        )
        load_ms = (time.perf_counter() - t0) * 1e3
        alloc_mb = torch.cuda.memory_allocated(dev) / 1e6

        prompt_len = int(args.prompt_len)
        gen_len = int(args.gen_len)
        if prompt_len <= 0 or gen_len <= 0 or (prompt_len + gen_len) > model.kv.max_pos:
            raise ValueError(
                f"prompt_len({prompt_len}) + gen_len({gen_len}) must be in 1..{model.kv.max_pos}"
            )
        prompt_toks = [int((i * 17 + 5) % model.meta.vocab_size) for i in range(prompt_len)]

        # Warmup prefill (full chunk so Triton JIT is excluded from timed run) + eager/graph decode
        v_mod = model.meta.vocab_size
        model.reset()
        _ = model.prefill(prompt_toks[: min(256, prompt_len)], compute_last_logits=True)
        model.use_cuda_graph = False
        _ = model.forward_token(11 % v_mod, compute_logits=True)
        model.use_cuda_graph = True
        _ = model.forward_token(13 % v_mod, compute_logits=True)
        torch.cuda.synchronize(dev)

        # 1. Timed Prefill
        model.reset()
        torch.cuda.synchronize(dev)
        t_pre0 = time.perf_counter()
        logits = model.prefill(prompt_toks, compute_last_logits=True)
        torch.cuda.synchronize(dev)
        pre_s = time.perf_counter() - t_pre0
        assert logits is not None and bool(torch.isfinite(logits).all().item())
        prefill_tok_s = prompt_len / max(pre_s, 1e-9)

        # 2. Timed Eager Decode
        model.use_cuda_graph = False
        tok = int(torch.argmax(logits).item())
        torch.cuda.synchronize(dev)
        t_eag0 = time.perf_counter()
        for step in range(gen_len):
            logits_d, _ = model.forward_token(tok, compute_logits=True, record_stats=False)
            assert logits_d is not None
            tok = int(torch.argmax(logits_d).item())
        torch.cuda.synchronize(dev)
        eag_s = time.perf_counter() - t_eag0
        eager_tok_s = gen_len / max(eag_s, 1e-9)

        # 3. Timed CUDA Graph Decode (re-prefill same prompt for fair ctx length)
        model.reset()
        logits = model.prefill(prompt_toks, compute_last_logits=True)
        assert logits is not None
        model.use_cuda_graph = True
        tok = int(torch.argmax(logits).item())
        torch.cuda.synchronize(dev)
        t_cg0 = time.perf_counter()
        for step in range(gen_len):
            logits_d, _ = model.forward_token(
                tok, compute_logits=True, record_stats=(step == gen_len - 1)
            )
            assert logits_d is not None
            tok = int(torch.argmax(logits_d).item())
        torch.cuda.synchronize(dev)
        cg_s = time.perf_counter() - t_cg0
        graph_tok_s = gen_len / max(cg_s, 1e-9)
        assert bool(torch.isfinite(logits_d).all().item())

        total_rows = model.meta.num_hidden_layers * model.meta.intermediate_size
        act_rows = int(model.ws.active_ffn_dev.item()) if model.is_reglu2 else total_rows
        act_pct = 100.0 * float(act_rows) / float(max(1, total_rows))

        peak_mb = torch.cuda.max_memory_allocated(dev) / 1e6
        bytes_per_tok = _decode_bytes_per_token(model, act_pct)
        bw_gb_s = (bytes_per_tok * graph_tok_s) / 1e9
        peak_bw = _estimate_peak_gbps(gpu_name)
        bw_pct = f" ({100.0 * bw_gb_s / peak_bw:.1f}% of {peak_bw:.0f} GB/s)" if peak_bw else ""

        print(f"\n=== Ralph GPU Benchmark ({gpu_name}, {triton_gemm.backend_name(dev)}) ===")
        print(f"Model:      L={model.meta.num_hidden_layers} H={model.meta.hidden_size} I={model.meta.intermediate_size} "
              f"ctx={model.kv.max_pos} FFN={model.meta.ffn_type} kv={model.kv.kv_dtype}")
        print(f"VRAM:       weights={model.weights.weights_vram_bytes/1e6:.2f} MB | kv={model.kv.kv_vram_bytes/1e6:.2f} MB | "
              f"ws={model.ws.workspace_vram_bytes/1e6:.2f} MB | alloc={alloc_mb:.2f} MB | peak={peak_mb:.2f} MB")
        print(f"Load:       {load_ms:.1f} ms")
        print(f"Prefill:    {prefill_tok_s:.2f} tok/s ({prompt_len} toks in {pre_s*1e3:.2f} ms)")
        print(f"Decode Eag: {eager_tok_s:.2f} tok/s ({eag_s*1e3/gen_len:.2f} ms/tok)")
        print(f"Decode CG:  {graph_tok_s:.2f} tok/s ({cg_s*1e3/gen_len:.2f} ms/tok) | "
              f"W_up active={act_pct:.1f}% | est BW={bw_gb_s:.2f} GB/s{bw_pct}")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def cmd_run(args: argparse.Namespace) -> int:
    model = RalphGpuModel.from_file(
        args.model,
        device=args.device,
        verify=VerifyMode.FAST_LOCAL if args.fast_open else VerifyMode.STRICT,
        max_pos_override=args.ctx_len,
        use_cuda_graph=not args.no_cuda_graph,
        fp16_act=args.fp16_act,
        cpu_embed=args.cpu_embed,
        kv_dtype=args.kv_dtype,
    )
    tok = ChatTokenizer(args.tokenizer)
    if tok.vocab_size > model.meta.vocab_size:
        raise ValueError(f"Tokenizer vocab_size {tok.vocab_size} > model vocab_size {model.meta.vocab_size}")
    params = SamplingParams(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    params.validate()
    gen = torch.Generator(device=model.device).manual_seed(params.seed)

    sys_ids: List[int] = (
        tok.encode_chatml([{"role": "system", "content": args.system_prompt}], add_generation_prompt=False)
        if args.system_prompt
        else []
    )

    def _generate_turn(prompt_ids: List[int]) -> None:
        if len(prompt_ids) + len(sys_ids) + 1 >= model.kv.max_pos:
            print(f"\n[error] Turn exceeds max context ({len(prompt_ids)} + sys >= {model.kv.max_pos}).", flush=True)
            return
        if model.kv.seq_len + len(prompt_ids) + 1 >= model.kv.max_pos:
            print("[warn] Context full; resetting KV cache.", flush=True)
            model.reset()
            if sys_ids:
                model.prefill(sys_ids, compute_last_logits=False)
        logits = model.prefill(prompt_ids, compute_last_logits=True)
        assert logits is not None
        limit = min(args.max_tokens, model.kv.max_pos - model.kv.seq_len)
        out_ids: List[int] = []
        recent = list(prompt_ids[-64:])
        prev_text = ""

        for step in range(limit):
            nxt = sample_next_token(logits, params, recent_tokens=recent, generator=gen)
            if nxt == tok.eos_id or (tok.im_end_id is not None and nxt == tok.im_end_id):
                if model.kv.seq_len < model.kv.max_pos:
                    model.forward_token(nxt, compute_logits=False)
                break
            out_ids.append(nxt)
            recent.append(nxt)
            if len(recent) > 64:
                recent.pop(0)
            decoded = tok.decode(out_ids)
            safe_dec = decoded.rstrip("\ufffd")
            if len(safe_dec) > len(prev_text):
                sys.stdout.write(safe_dec[len(prev_text) :])
                sys.stdout.flush()
                prev_text = safe_dec
            if model.kv.seq_len >= model.kv.max_pos:
                break
            compute = (step + 1) < limit
            logits, _ = model.forward_token(nxt, compute_logits=compute)
            if not compute:
                if tok.im_end_id is not None and model.kv.seq_len < model.kv.max_pos:
                    model.forward_token(tok.im_end_id, compute_logits=False)
        final_dec = tok.decode(out_ids)
        if len(final_dec) > len(prev_text):
            sys.stdout.write(final_dec[len(prev_text) :])
        print("", flush=True)

    if args.chat:
        if sys_ids:
            if len(sys_ids) >= model.kv.max_pos:
                raise ValueError(f"system_prompt length {len(sys_ids)} >= max_pos {model.kv.max_pos}")
            model.prefill(sys_ids, compute_last_logits=False)
        while True:
            try:
                user_msg = input("user> ")
            except EOFError:
                break
            if user_msg.strip().lower() in ("/quit", "/exit"):
                break
            if not user_msg.strip():
                continue
            turn_ids = tok.encode_chatml([{"role": "user", "content": user_msg}], add_generation_prompt=True)
            sys.stdout.write("assistant> ")
            sys.stdout.flush()
            _generate_turn(turn_ids)
        return 0

    if not args.prompt:
        raise ValueError("Pass --prompt <text> or --chat")
    ids = tok.encode_chatml([{"role": "user", "content": args.prompt}], add_generation_prompt=True)
    if sys_ids:
        if len(sys_ids) + len(ids) + 1 >= model.kv.max_pos:
            raise ValueError("Combined system_prompt + prompt exceeds max context")
        model.prefill(sys_ids, compute_last_logits=False)
    _generate_turn(ids)
    return 0


class _SharedServerState:
    def __init__(
        self,
        model: RalphGpuModel,
        tok: ChatTokenizer,
        model_id: str,
        seed: int,
    ) -> None:
        self.model = model
        self.tok = tok
        self.model_id = model_id
        self.lock = threading.Lock()
        self.sem = threading.BoundedSemaphore(_MAX_CONCURRENT_REQUESTS)
        self.last_tokens: List[int] = []
        self.generator = torch.Generator(device=model.device).manual_seed(seed)


def _match_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _is_localhost_origin(origin: Optional[str]) -> Optional[str]:
    if not origin:
        return None
    try:
        u = urlparse(origin)
        if u.scheme in ("http", "https") and u.hostname in ("localhost", "127.0.0.1", "::1"):
            return origin
    except Exception:
        return None
    return None


def _make_handler(shared: _SharedServerState):
    class RalphHttpHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def setup(self) -> None:
            super().setup()
            self.close_connection = True
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.connection.settimeout(_HEADER_TIMEOUT_SECS)
            except OSError:
                pass

        def parse_request(self) -> bool:
            ok = super().parse_request()
            if not ok:
                return False
            # Enforce cumulative HTTP header cap and restore request socket timeout
            total_hdr = len(self.raw_requestline)
            for k, v in self.headers.items():
                total_hdr += len(k) + len(v) + 4
                if total_hdr > _MAX_HEADER_BYTES:
                    self.send_error(431, "Request Header Fields Too Large")
                    self.close_connection = True
                    return False
            try:
                self.connection.settimeout(_SOCKET_TIMEOUT_SECS)
            except OSError:
                pass
            return True

        def _drain_and_close_early(self) -> None:
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(0.05)
                drained = 0
                while drained < 65536:
                    chunk = self.rfile.read1(4096) if hasattr(self.rfile, "read1") else self.rfile.read(4096)
                    if not chunk:
                        break
                    drained += len(chunk)
            except OSError:
                pass

        def _send_json(
            self, status: int, obj: Dict[str, Any], cors_origin: Optional[str] = None, early_close: bool = False
        ) -> None:
            self.close_connection = True
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Vary", "Origin")
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            if early_close:
                self._drain_and_close_early()

        def _read_bounded_body(self) -> Tuple[Optional[bytes], Optional[Tuple[int, str]]]:
            if self.headers.get_all("Transfer-Encoding"):
                return None, (501, "Transfer-Encoding: chunked is not supported")
            cl_vals = self.headers.get_all("Content-Length") or []
            if len(cl_vals) > 1:
                return None, (400, "Duplicate Content-Length header rejected")
            if not cl_vals:
                return b"", None
            try:
                cl = int(cl_vals[0].strip())
            except ValueError:
                return None, (400, "Invalid Content-Length header")
            if cl < 0 or cl > _MAX_BODY_BYTES:
                return None, (413, f"Request body {cl} exceeds {_MAX_BODY_BYTES} byte limit")
            if self.headers.get("Expect", "").lower() == "100-continue":
                self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                self.wfile.flush()
            data = self.rfile.read(cl)
            if len(data) != cl:
                return None, (400, "Truncated request body")
            return data, None

        def do_OPTIONS(self) -> None:
            self.close_connection = True
            cors = _is_localhost_origin(self.headers.get("Origin"))
            self.send_response(204)
            self.send_header("Vary", "Origin")
            if cors:
                self.send_header("Access-Control-Allow-Origin", cors)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Connection", "close")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            cors = _is_localhost_origin(self.headers.get("Origin"))
            if path == "/health":
                self._send_json(
                    200,
                    {"status": "ok", "model": shared.model_id, "backend": triton_gemm.backend_name(shared.model.device)},
                    cors,
                )
            elif path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": shared.model_id, "object": "model"}]},
                    cors,
                )
            else:
                self._send_json(404, {"error": {"message": "Not found"}}, cors)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            cors = _is_localhost_origin(self.headers.get("Origin"))
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "Not found"}}, cors, early_close=True)
                return

            body, err = self._read_bounded_body()
            if err is not None:
                self._send_json(err[0], {"error": {"message": err[1]}}, cors, early_close=True)
                return
            assert body is not None
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}}, cors)
                return
            if not isinstance(req, dict):
                self._send_json(400, {"error": {"message": "Request body must be a JSON object"}}, cors)
                return

            messages = req.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                self._send_json(400, {"error": {"message": "messages must be a non-empty list of objects"}}, cors)
                return

            prompt_ids = shared.tok.encode_chatml(messages, add_generation_prompt=True)
            max_pos = shared.model.kv.max_pos
            if len(prompt_ids) == 0 or len(prompt_ids) >= max_pos:
                self._send_json(
                    400,
                    {"error": {"message": f"Prompt length {len(prompt_ids)} out of range 1..{max_pos - 1}"}},
                    cors,
                )
                return

            raw_max_toks = req.get("max_tokens")
            if raw_max_toks is None:
                raw_max_toks = req.get("max_completion_tokens")
            if raw_max_toks is None:
                raw_max_toks = 256
            if isinstance(raw_max_toks, bool) or not isinstance(raw_max_toks, int) or raw_max_toks < 0:
                self._send_json(400, {"error": {"message": "max_tokens must be int >= 0"}}, cors)
                return
            max_toks = min(raw_max_toks, max_pos - len(prompt_ids))

            try:
                raw_temp = 0.7 if req.get("temperature") is None else req.get("temperature")
                raw_top_k = 40 if req.get("top_k") is None else req.get("top_k")
                raw_top_p = 0.9 if req.get("top_p") is None else req.get("top_p")
                raw_rp = 1.05 if req.get("repetition_penalty") is None else req.get("repetition_penalty")
                if any(isinstance(v, bool) for v in (raw_temp, raw_top_k, raw_top_p, raw_rp)):
                    raise ValueError("Sampling parameters cannot be booleans")
                params = SamplingParams(
                    temperature=float(raw_temp),
                    top_k=int(raw_top_k) if isinstance(raw_top_k, int) else (_ for _ in ()).throw(ValueError("top_k must be int")),
                    top_p=float(raw_top_p),
                    repetition_penalty=float(raw_rp),
                )
                params.validate()
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"error": {"message": str(exc)}}, cors)
                return

            stop_raw = req.get("stop")
            stops: List[str] = []
            if isinstance(stop_raw, str) and stop_raw:
                stops = [stop_raw]
            elif isinstance(stop_raw, list):
                stops = [s for s in stop_raw if isinstance(s, str) and s][:16]
            max_stop_len = max((len(s) for s in stops), default=0)

            stream = bool(req.get("stream") or False)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not shared.sem.acquire(blocking=False):
                self._send_json(503, {"error": {"message": "Server busy"}}, cors)
                return
            try:
                out_ids: List[int] = []
                committed_ids: List[int] = []
                finish_reason = "length"
                sse_open = False
                client_disconnected = False

                def _write_sse(payload: bytes) -> bool:
                    nonlocal client_disconnected
                    if client_disconnected:
                        return False
                    try:
                        self.wfile.write(payload)
                        self.wfile.flush()
                        return True
                    except OSError:
                        client_disconnected = True
                        return False

                def _write_sse_json(obj: dict) -> bool:
                    return _write_sse(f"data: {json.dumps(obj, separators=(',', ':'))}\n\n".encode("utf-8"))

                with shared.lock:
                    model = shared.model
                    tok = shared.tok
                    try:
                        if stream:
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Vary", "Origin")
                            if cors:
                                self.send_header("Access-Control-Allow-Origin", cors)
                            self.send_header("Connection", "close")
                            self.end_headers()
                            sse_open = True
                            first = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": shared.model_id,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                            }
                            _write_sse_json(first)

                        if max_toks == 0:
                            final_text = ""
                            finish_reason = "length"
                        elif not client_disconnected:
                            # Exact prefix KV cache reuse across turns
                            pref = _match_prefix_len(shared.last_tokens, prompt_ids)
                            if pref == len(shared.last_tokens) and pref > 0 and pref < len(prompt_ids):
                                delta_ids = prompt_ids[pref:]
                            else:
                                model.reset()
                                shared.last_tokens = []
                                delta_ids = prompt_ids

                            logits = model.prefill(delta_ids, compute_last_logits=True)
                            assert logits is not None
                            committed_ids = list(prompt_ids)
                            recent = list(prompt_ids[-64:])
                            prev_emitted = ""
                            hold_len = max(0, max_stop_len - 1)
                            full_text = ""

                            for step in range(max_toks):
                                nxt = sample_next_token(logits, params, recent_tokens=recent, generator=shared.generator)
                                if nxt == tok.eos_id or (tok.im_end_id is not None and nxt == tok.im_end_id):
                                    finish_reason = "stop"
                                    if model.kv.seq_len < model.kv.max_pos:
                                        model.forward_token(nxt, compute_logits=False)
                                        committed_ids.append(nxt)
                                    break
                                out_ids.append(nxt)
                                recent.append(nxt)
                                if len(recent) > 64:
                                    recent.pop(0)

                                full_text = tok.decode(out_ids)
                                earliest_idx = -1
                                for s in stops:
                                    idx_s = full_text.find(s)
                                    if idx_s != -1 and (earliest_idx == -1 or idx_s < earliest_idx):
                                        earliest_idx = idx_s
                                if earliest_idx != -1:
                                    full_text = full_text[:earliest_idx]
                                    finish_reason = "stop"
                                    break

                                emit_limit = max(len(prev_emitted), len(full_text) - hold_len)
                                safe_sub = full_text[:emit_limit].rstrip("\ufffd")
                                if len(safe_sub) > len(prev_emitted):
                                    piece = safe_sub[len(prev_emitted) :]
                                    prev_emitted = safe_sub
                                    if stream and piece:
                                        pkt = {
                                            "id": req_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": shared.model_id,
                                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                                        }
                                        if not _write_sse_json(pkt):
                                            break

                                if step + 1 < max_toks and model.kv.seq_len < model.kv.max_pos:
                                    logits, _ = model.forward_token(nxt, compute_logits=True)
                                    committed_ids.append(nxt)
                                else:
                                    if model.kv.seq_len < model.kv.max_pos:
                                        model.forward_token(nxt, compute_logits=False)
                                        committed_ids.append(nxt)
                                    break

                            if not client_disconnected and len(full_text) > len(prev_emitted):
                                tail = full_text[len(prev_emitted) :]
                                if stream and tail:
                                    pkt = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": shared.model_id,
                                        "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
                                    }
                                    _write_sse_json(pkt)
                            final_text = full_text
                            shared.last_tokens = committed_ids
                    except Exception:
                        model.reset()
                        shared.last_tokens = []
                        if sse_open:
                            return
                        raise

                if stream:
                    if not client_disconnected:
                        done_pkt = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": shared.model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        if _write_sse_json(done_pkt):
                            _write_sse(b"data: [DONE]\n\n")
                else:
                    resp = {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": shared.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": final_text},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(out_ids),
                            "total_tokens": len(prompt_ids) + len(out_ids),
                        },
                    }
                    self._send_json(200, resp, cors)
            finally:
                shared.sem.release()

    return RalphHttpHandler


class _ThreadedHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _ThreadedHttpServerV6(_ThreadedHttpServer):
    address_family = socket.AF_INET6


def start_server(
    model: RalphGpuModel,
    tok: ChatTokenizer,
    host: str = "127.0.0.1",
    port: int = 8080,
    model_id: str = "ralph-0.01",
    seed: int = 42,
) -> _ThreadedHttpServer:
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"[SECURITY WARNING] ralph_gpu serve binding unauthenticated HTTP API on non-loopback host {host!r}",
            file=sys.stderr,
            flush=True,
        )
    shared = _SharedServerState(model=model, tok=tok, model_id=model_id, seed=seed)
    srv_cls = _ThreadedHttpServerV6 if ":" in host else _ThreadedHttpServer
    return srv_cls((host, port), _make_handler(shared))


def cmd_serve(args: argparse.Namespace) -> int:
    model = RalphGpuModel.from_file(
        args.model,
        device=args.device,
        verify=VerifyMode.FAST_LOCAL if args.fast_open else VerifyMode.STRICT,
        max_pos_override=args.ctx_len,
        use_cuda_graph=not args.no_cuda_graph,
        fp16_act=args.fp16_act,
        cpu_embed=args.cpu_embed,
        kv_dtype=args.kv_dtype,
    )
    tok = ChatTokenizer(args.tokenizer)
    model_name = args.model_name if args.model_name else args.model.stem
    srv = start_server(model, tok, host=args.host, port=args.port, model_id=model_name, seed=args.seed)
    actual_port = srv.server_address[1]
    print(f"[ralph_gpu serve] Listening on http://{args.host}:{actual_port} ({triton_gemm.backend_name(model.device)})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ralph_gpu", description="Ralph Zero-Repack GPU Runtime")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("bench", help="Benchmark prefill & CUDA-Graph decode throughput on GPU")
    pb.add_argument("--model", type=Path, default=None, help="Path to .ralph file")
    pb.add_argument("--synthetic-p2b", action="store_true", help="Benchmark temporary synthetic 506.14M-parameter model")
    pb.add_argument("--prompt-len", type=int, default=512)
    pb.add_argument("--gen-len", type=int, default=128)
    pb.add_argument("--ctx-len", type=int, default=None)
    pb.add_argument("--device", type=str, default="cuda:0")
    pb.add_argument("--fast-open", action="store_true")
    pb.add_argument("--fp16-act", action="store_true", help="Disable prmt+__dp4a Q8_1 decode and use legacy FP16 activation GEMV")
    pb.add_argument("--cpu-embed", action="store_true", help="Keep untied embed_tokens in Host RAM to save ~437 MB VRAM (CUDA-Graph safe)")
    pb.add_argument("--kv-dtype", choices=("fp16", "q8"), default="fp16", help="KV cache dtype: fp16 (default) or q8 (~2x KV VRAM reduction)")

    pr = sub.add_parser("run", help="Run single prompt or interactive --chat REPL on GPU")
    pr.add_argument("--model", type=Path, required=True)
    pr.add_argument("--tokenizer", type=Path, required=True)
    pr.add_argument("--prompt", type=str, default=None)
    pr.add_argument("--system-prompt", type=str, default=None)
    pr.add_argument("--chat", action="store_true")
    pr.add_argument("--max-tokens", type=int, default=256)
    pr.add_argument("--ctx-len", type=int, default=None)
    pr.add_argument("--temperature", type=float, default=0.7)
    pr.add_argument("--top-k", type=int, default=40)
    pr.add_argument("--top-p", type=float, default=0.9)
    pr.add_argument("--repetition-penalty", type=float, default=1.05)
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--device", type=str, default="cuda:0")
    pr.add_argument("--fast-open", action="store_true")
    pr.add_argument("--no-cuda-graph", action="store_true")
    pr.add_argument("--fp16-act", action="store_true", help="Disable prmt+__dp4a Q8_1 decode and use legacy FP16 activation GEMV")
    pr.add_argument("--cpu-embed", action="store_true", help="Keep untied embed_tokens in Host RAM to save ~437 MB VRAM (CUDA-Graph safe)")
    pr.add_argument("--kv-dtype", choices=("fp16", "q8"), default="fp16", help="KV cache dtype: fp16 (default) or q8 (~2x KV VRAM reduction)")

    ps = sub.add_parser("serve", help="Serve OpenAI-compatible /v1/chat/completions HTTP API")
    ps.add_argument("--model", type=Path, required=True)
    ps.add_argument("--tokenizer", type=Path, required=True)
    ps.add_argument("--host", type=str, default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8080)
    ps.add_argument("--model-name", type=str, default=None, help="Model ID reported by /v1/models (default: model file stem)")
    ps.add_argument("--ctx-len", type=int, default=None)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--device", type=str, default="cuda:0")
    ps.add_argument("--fast-open", action="store_true")
    ps.add_argument("--no-cuda-graph", action="store_true")
    ps.add_argument("--fp16-act", action="store_true", help="Disable prmt+__dp4a Q8_1 decode and use legacy FP16 activation GEMV")
    ps.add_argument("--cpu-embed", action="store_true", help="Keep untied embed_tokens in Host RAM to save ~437 MB VRAM (CUDA-Graph safe)")
    ps.add_argument("--kv-dtype", choices=("fp16", "q8"), default="fp16", help="KV cache dtype: fp16 (default) or q8 (~2x KV VRAM reduction)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "bench":
        return cmd_bench(args)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "serve":
        return cmd_serve(args)
    return 1
