from __future__ import annotations

import ctypes
import time
from pathlib import Path
from typing import Any

from runtime_c.build_host import build_host_library


class _NodusFileInfo(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("quant_mode", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("seq_len", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("is_transformer", ctypes.c_uint32),
        ("tf_flags", ctypes.c_uint32),
        ("first_in_features", ctypes.c_uint32),
        ("last_out_features", ctypes.c_uint32),
        ("file_size_bytes", ctypes.c_uint64),
        ("sram_bytes_default", ctypes.c_uint64),
    ]


class _NodusExecStats(ctypes.Structure):
    _fields_ = [
        ("storage_bytes_read", ctypes.c_uint64),
        ("dense_bytes_baseline", ctypes.c_uint64),
        ("storage_read_calls", ctypes.c_uint32),
        ("ffn_neurons_total", ctypes.c_uint64),
        ("ffn_neurons_executed", ctypes.c_uint64),
        ("ffn_neurons_skipped", ctypes.c_uint64),
        ("blocks_executed", ctypes.c_uint32),
        ("blocks_skipped", ctypes.c_uint32),
        ("sram_used_bytes", ctypes.c_size_t),
    ]


def _find_tokenizer_path(model_path: Path) -> Path | None:
    for cand in (
        model_path.parent / "tokenizer.json",
        model_path.with_suffix(".tokenizer.json"),
    ):
        if cand.is_file():
            return cand
    return None


def _load_tokenizer(tok_path: Path | None) -> Any | None:
    if tok_path is None:
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore

        return Tokenizer.from_file(str(tok_path))
    except Exception:
        return None


def _parse_token_ids(text: str, vocab_size: int) -> list[int]:
    raw = text.replace(",", " ").split()
    ids: list[int] = []
    for tok in raw:
        try:
            v = int(tok)
            if 0 <= v < vocab_size:
                ids.append(v)
        except ValueError:
            pass
    if not ids:
        # Metin verilmişse fakat tokenizer yoksa UTF-8 baytlarını deterministik token ID'ye eşle
        data = text.encode("utf-8") or b"\x01"
        ids = [int(b) % max(1, vocab_size) for b in data[:32]]
    return ids


class NodusC99Engine:
    """
    Derlenmiş libnodus.{dylib,so,dll} paylaşımlı kütüphanesini ctypes üzerinden
    doğrudan çağıran çapraz platform C99 motor köprüsü.
    """

    def __init__(self, lib_path: str | Path | None = None):
        path = Path(lib_path) if lib_path is not None else build_host_library()
        self.lib_path = path
        self.lib = ctypes.CDLL(str(path))
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        lib = self.lib
        lib.nodus_host_inspect_file.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.POINTER(_NodusFileInfo),
        ]
        lib.nodus_host_inspect_file.restype = ctypes.c_int

        lib.nodus_host_mlp_open.argtypes = [ctypes.c_char_p]
        lib.nodus_host_mlp_open.restype = ctypes.c_void_p

        lib.nodus_host_mlp_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        lib.nodus_host_mlp_forward.restype = ctypes.c_int

        lib.nodus_host_mlp_close.argtypes = [ctypes.c_void_p]
        lib.nodus_host_mlp_close.restype = None

        lib.nodus_host_llm_open.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_size_t,
        ]
        lib.nodus_host_llm_open.restype = ctypes.c_void_p

        lib.nodus_host_llm_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_NodusExecStats),
        ]
        lib.nodus_host_llm_step.restype = ctypes.c_int

        lib.nodus_host_llm_reset_kv.argtypes = [ctypes.c_void_p]
        lib.nodus_host_llm_reset_kv.restype = None

        lib.nodus_host_llm_sram_bytes.argtypes = [ctypes.c_void_p]
        lib.nodus_host_llm_sram_bytes.restype = ctypes.c_size_t

        lib.nodus_host_llm_close.argtypes = [ctypes.c_void_p]
        lib.nodus_host_llm_close.restype = None

    def inspect_model(
        self,
        model_path: str | Path,
        max_seq_len: int = 128,
        weight_slab_bytes: int = 4096,
    ) -> dict[str, Any]:
        p = Path(model_path).resolve()
        info = _NodusFileInfo()
        rc = self.lib.nodus_host_inspect_file(
            str(p).encode("utf-8"),
            int(max_seq_len),
            int(weight_slab_bytes),
            ctypes.byref(info),
        )
        if rc != 0:
            raise ValueError(f"Geçersiz .nodus dosyası (rc={rc}): {p}")

        tok_path = _find_tokenizer_path(p)
        sram = int(info.sram_bytes_default)
        return {
            "name": p.name,
            "path": str(p),
            "version": int(info.version),
            "quant_mode": int(info.quant_mode),
            "kind": "llm_v5" if info.is_transformer else "mlp",
            "dim": int(info.dim),
            "hidden_dim": int(info.hidden_dim),
            "n_layers": int(info.n_layers),
            "n_heads": int(info.n_heads),
            "n_kv_heads": int(info.n_kv_heads),
            "head_dim": int(info.head_dim),
            "n_blocks": int(info.n_blocks),
            "vocab_size": int(info.vocab_size),
            "seq_len": int(info.seq_len),
            "group_size": int(info.group_size),
            "first_in_features": int(info.first_in_features),
            "last_out_features": int(info.last_out_features),
            "file_size_bytes": int(info.file_size_bytes),
            "sram_bytes": sram,
            "fits_esp32_320kb": sram <= 327680,
            "has_tokenizer": tok_path is not None,
            "tokenizer_path": str(tok_path) if tok_path is not None else None,
        }

    def scan_models(self, search_dirs: list[str | Path]) -> list[dict[str, Any]]:
        seen: set[Path] = set()
        results: list[dict[str, Any]] = []
        for d in search_dirs:
            root = Path(d)
            if not root.exists():
                continue
            candidates = [root] if root.is_file() else sorted(root.rglob("*.nodus"))
            for path in candidates:
                rp = path.resolve()
                if rp in seen or not rp.is_file():
                    continue
                seen.add(rp)
                try:
                    results.append(self.inspect_model(rp))
                except Exception:
                    continue
        results.sort(key=lambda m: (0 if m["kind"] == "llm_v5" else 1, m["name"].lower()))
        return results

    def run_mlp(self, model_path: str | Path, input_values: list[float]) -> dict[str, Any]:
        meta = self.inspect_model(model_path)
        in_len = int(meta["first_in_features"])
        out_len = int(meta["last_out_features"])
        if len(input_values) != in_len:
            raise ValueError(f"Giriş vektör uzunluğu {len(input_values)} != beklenen {in_len}")

        handle = self.lib.nodus_host_mlp_open(str(Path(model_path).resolve()).encode("utf-8"))
        if not handle:
            raise RuntimeError(f"MLP modeli açılamadı: {model_path}")
        try:
            in_arr = (ctypes.c_float * in_len)(*[float(v) for v in input_values])
            out_arr = (ctypes.c_float * out_len)()
            t0 = time.perf_counter()
            rc = self.lib.nodus_host_mlp_forward(handle, in_arr, in_len, out_arr, out_len)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            if rc < 0:
                raise RuntimeError(f"C99 MLP çıkarım hatası: rc={rc}")
            out_list = [float(out_arr[i]) for i in range(out_len)]
            argmax = max(range(out_len), key=lambda i: out_list[i]) if out_len > 0 else 0
            return {
                "kind": "mlp",
                "output": out_list,
                "argmax": argmax,
                "latency_us": round(elapsed_us, 2),
                "sram_bytes": meta["sram_bytes"],
                "file_size_bytes": meta["file_size_bytes"],
            }
        finally:
            self.lib.nodus_host_mlp_close(handle)

    def run_llm(
        self,
        model_path: str | Path,
        prompt: str = "",
        token_ids: list[int] | None = None,
        max_new_tokens: int = 12,
        ffn_active_ratio: float = 0.35,
        ffn_min_active: int = 16,
        early_exit_delta_tol: float = 0.0,
        max_seq_len: int = 128,
        weight_slab_bytes: int = 4096,
    ) -> dict[str, Any]:
        p = Path(model_path).resolve()
        meta = self.inspect_model(p, max_seq_len=max_seq_len, weight_slab_bytes=weight_slab_bytes)
        if meta["kind"] != "llm_v5":
            raise ValueError("Seçilen model v5 Transformer (.nodus) değil.")

        vocab_size = int(meta["vocab_size"])
        tok = _load_tokenizer(_find_tokenizer_path(p))

        if token_ids is not None and len(token_ids) > 0:
            prompt_ids = [int(t) % vocab_size for t in token_ids]
            used_tokenizer = False
        elif tok is not None and prompt:
            enc = tok.encode(prompt)
            prompt_ids = [int(t) % vocab_size for t in enc.ids] or [0]
            used_tokenizer = True
        else:
            prompt_ids = _parse_token_ids(prompt or "1 2 3", vocab_size)
            used_tokenizer = False

        seq_cap = max(len(prompt_ids) + max_new_tokens + 1, min(max_seq_len, max(32, meta["seq_len"])))
        handle = self.lib.nodus_host_llm_open(str(p).encode("utf-8"), int(seq_cap), int(weight_slab_bytes))
        if not handle:
            raise RuntimeError(f"v5 LLM modeli açılamadı: {p}")

        try:
            generated_ids: list[int] = []
            total_bytes_read = 0
            total_dense_baseline = 0
            total_read_calls = 0
            total_ffn = 0
            total_ffn_exec = 0
            total_ffn_skip = 0
            total_blocks_exec = 0
            total_blocks_skip = 0
            sram_used = int(self.lib.nodus_host_llm_sram_bytes(handle))

            argmax_c = ctypes.c_uint32(0)
            stats_c = _NodusExecStats()

            t0 = time.perf_counter()
            pos = 0
            last_next = 0
            # 1. Prefill
            for tid in prompt_ids:
                if pos >= seq_cap:
                    break
                rc = self.lib.nodus_host_llm_step(
                    handle,
                    int(tid),
                    int(pos),
                    float(ffn_active_ratio),
                    int(ffn_min_active),
                    float(early_exit_delta_tol),
                    None,
                    ctypes.byref(argmax_c),
                    ctypes.byref(stats_c),
                )
                if rc != 0:
                    raise RuntimeError(f"C99 LLM prefill hatası (pos={pos}): rc={rc}")
                last_next = int(argmax_c.value)
                total_bytes_read += int(stats_c.storage_bytes_read)
                total_dense_baseline += int(stats_c.dense_bytes_baseline)
                total_read_calls += int(stats_c.storage_read_calls)
                total_ffn += int(stats_c.ffn_neurons_total)
                total_ffn_exec += int(stats_c.ffn_neurons_executed)
                total_ffn_skip += int(stats_c.ffn_neurons_skipped)
                total_blocks_exec += int(stats_c.blocks_executed)
                total_blocks_skip += int(stats_c.blocks_skipped)
                pos += 1

            # 2. Autoregressive token üretimi
            cur_tok = last_next
            for _ in range(max(0, int(max_new_tokens))):
                generated_ids.append(cur_tok)
                if pos >= seq_cap or len(generated_ids) >= int(max_new_tokens):
                    break
                rc = self.lib.nodus_host_llm_step(
                    handle,
                    int(cur_tok),
                    int(pos),
                    float(ffn_active_ratio),
                    int(ffn_min_active),
                    float(early_exit_delta_tol),
                    None,
                    ctypes.byref(argmax_c),
                    ctypes.byref(stats_c),
                )
                if rc != 0:
                    raise RuntimeError(f"C99 LLM üretim hatası (pos={pos}): rc={rc}")
                cur_tok = int(argmax_c.value)
                total_bytes_read += int(stats_c.storage_bytes_read)
                total_dense_baseline += int(stats_c.dense_bytes_baseline)
                total_read_calls += int(stats_c.storage_read_calls)
                total_ffn += int(stats_c.ffn_neurons_total)
                total_ffn_exec += int(stats_c.ffn_neurons_executed)
                total_ffn_skip += int(stats_c.ffn_neurons_skipped)
                total_blocks_exec += int(stats_c.blocks_executed)
                total_blocks_skip += int(stats_c.blocks_skipped)
                pos += 1

            elapsed_s = max(1e-9, time.perf_counter() - t0)
            steps = max(1, pos)
            io_reduction_pct = (
                (1.0 - (total_bytes_read / float(total_dense_baseline))) * 100.0
                if total_dense_baseline > 0
                else 0.0
            )
            ffn_skip_pct = (total_ffn_skip / float(total_ffn)) * 100.0 if total_ffn > 0 else 0.0
            decoded_text = tok.decode(generated_ids) if (tok is not None and used_tokenizer) else None

            return {
                "kind": "llm_v5",
                "prompt_token_ids": prompt_ids,
                "generated_token_ids": generated_ids,
                "generated_text": decoded_text,
                "used_tokenizer": used_tokenizer,
                "telemetry": {
                    "steps": steps,
                    "elapsed_ms": round(elapsed_s * 1000.0, 2),
                    "ms_per_token": round((elapsed_s * 1000.0) / steps, 2),
                    "tokens_per_sec": round(steps / elapsed_s, 2),
                    "sram_used_bytes": sram_used,
                    "fits_esp32_320kb": sram_used <= 327680,
                    "storage_bytes_read": total_bytes_read,
                    "dense_bytes_baseline": total_dense_baseline,
                    "io_reduction_pct": round(io_reduction_pct, 2),
                    "storage_read_calls": total_read_calls,
                    "ffn_neurons_total": total_ffn,
                    "ffn_neurons_executed": total_ffn_exec,
                    "ffn_neurons_skipped": total_ffn_skip,
                    "ffn_skip_pct": round(ffn_skip_pct, 2),
                    "blocks_executed": total_blocks_exec,
                    "blocks_skipped": total_blocks_skip,
                },
            }
        finally:
            self.lib.nodus_host_llm_close(handle)
