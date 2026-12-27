from __future__ import annotations

import gc
import time
from typing import Any

import torch
import torch.nn as nn

from nodus_eval.baselines import QuantEvalConfig, quantize_linear_module


class _CaptureStop(Exception):
    """İlk Transformer bloğuna giren gerçek aktivasyonları yakaladıktan sonra durur."""


def _find_transformer_blocks(model: nn.Module) -> nn.ModuleList | None:
    """Qwen2 / Llama / SmolLM2 / GPTNeo mimarilerinden decoder blok listesini bulur."""
    for path in (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    return None


def _replace_child_module(root: nn.Module, target_name: str, new_mod: nn.Module) -> None:
    parts = target_name.split(".")
    parent: nn.Module = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _accumulate_block_hessians(
    block: nn.Module,
    batch_states: list[tuple[tuple[Any, ...], dict[str, Any]]],
    linear_names: list[str],
    max_sample_rows: int = 512,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, int]]:
    """
    Tek bir blok içindeki tüm nn.Linear katmanlarının girişlerinden:
      - Streaming tam-rank H_raw = sum(X^T @ X) (float64)
      - Sabit boyutlu aktivasyon alt örneği X_sample (float32, max_sample_rows)
    toplar; tam aktivasyonları RAM'de biriktirmez.
    """
    h_sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    samples: dict[str, list[torch.Tensor]] = {n: [] for n in linear_names}
    per_batch_cap = max(8, max_sample_rows // max(1, len(batch_states)))
    handles = []

    named_mods = dict(block.named_modules())
    for name in linear_names:
        mod = named_mods[name]

        def _make_hook(layer_name: str):
            def _hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
                x = inputs[0]
                if not isinstance(x, torch.Tensor):
                    return
                x2d = x.detach().reshape(-1, x.shape[-1])
                n_tok = int(x2d.shape[0])
                xd = x2d.double()
                gram = xd.T @ xd
                if layer_name in h_sums:
                    h_sums[layer_name] += gram
                    counts[layer_name] += n_tok
                else:
                    h_sums[layer_name] = gram
                    counts[layer_name] = n_tok

                if len(samples[layer_name]) == 0 or sum(s.shape[0] for s in samples[layer_name]) < max_sample_rows:
                    if n_tok <= per_batch_cap:
                        samples[layer_name].append(x2d.float().cpu())
                    else:
                        step = max(1, n_tok // per_batch_cap)
                        samples[layer_name].append(x2d[::step][:per_batch_cap].float().cpu())

            return _hook

        handles.append(mod.register_forward_hook(lambda m, inp, _out, fn=_make_hook(name): fn(m, inp)))

    try:
        with torch.no_grad():
            for args, kwargs in batch_states:
                block(*args, **kwargs)
    finally:
        for h in handles:
            h.remove()

    h_mats: dict[str, torch.Tensor] = {}
    x_samples: dict[str, torch.Tensor] = {}
    for name in linear_names:
        cnt = max(1, counts.get(name, 1))
        if name in h_sums:
            h_mats[name] = (2.0 / float(cnt)) * h_sums[name]
        if samples[name]:
            cat = torch.cat(samples[name], dim=0)[:max_sample_rows]
            x_samples[name] = cat

    return h_mats, x_samples, counts


def _quantize_sequential_generic(
    model: nn.Module,
    calib_inputs: list[Any],
    cfg: QuantEvalConfig,
    use_real_calib: bool,
    max_sample_rows: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """MLP / TinyML veya blok yapısı olmayan ağlarda katman katman gerçek aktivasyon kalibrasyonu."""
    rng = torch.Generator().manual_seed(seed)
    linear_names = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and (cfg.quantize_lm_head or "lm_head" not in name)
    ]

    # Tek seferde küçük modellerin gerçek aktivasyonlarını yakala veya sıralı yürüt
    stats = {"layers_quantized": 0}
    for name in linear_names:
        mod = dict(model.named_modules())[name]
        if not use_real_calib:
            in_f = mod.in_features
            x_syn = torch.randn((128, in_f), generator=rng, dtype=torch.float32)
            h_syn = (2.0 / 128.0) * (x_syn.double().T @ x_syn.double())
            qmod = quantize_linear_module(mod, cfg, H_raw=h_syn, X_sample=x_syn)
            _replace_child_module(model, name, qmod)
            stats["layers_quantized"] += 1
            continue

        buf: list[torch.Tensor] = []

        def _cap(_m: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
            t = inp[0]
            if isinstance(t, torch.Tensor):
                buf.append(t.detach().reshape(-1, t.shape[-1]).float().cpu())

        hook = mod.register_forward_hook(_cap)
        try:
            with torch.no_grad():
                for batch in calib_inputs:
                    if isinstance(batch, dict):
                        model(**batch)
                    elif isinstance(batch, tuple):
                        model(*batch)
                    else:
                        model(batch)
        finally:
            hook.remove()

        x_all = torch.cat(buf, dim=0) if buf else torch.randn((64, mod.in_features), generator=rng)
        h_raw = (2.0 / float(max(1, x_all.shape[0]))) * (x_all.double().T @ x_all.double())
        x_sub = x_all[:max_sample_rows]
        qmod = quantize_linear_module(mod, cfg, H_raw=h_raw, X_sample=x_sub)
        _replace_child_module(model, name, qmod)
        stats["layers_quantized"] += 1

    return stats


def calibrate_and_quantize_model(
    model: nn.Module,
    calib_inputs: list[Any] | None,
    cfg: QuantEvalConfig,
    max_sample_rows: int = 512,
    use_real_calib: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Herhangi bir PyTorch Transformer veya TinyML/MLP modelini yerinde (in-place)
    belirtilen kuantalama/rehabilitasyon moduna çevirir.

    Transformer modellerinde blok-blok sıralı kalibrasyon uygular:
      - Blok i girişlerini tek geçiste toplar (RAM dostu),
      - Blok i lineer katmanlarının Hessian (X^T X) matrislerini akışlı biriktirir,
      - Blok i'yi kuantalayıp bir sonraki blok i+1'in girişlerini günceller
        (sıralı GPTQ hata telafisi),
      - Her blok sonunda geçici Hessian belleklerini serbest bırakır.
    """
    t0 = time.perf_counter()
    model.eval()
    method = cfg.method

    if method == "fp32":
        return {"method": method, "layers_quantized": 0, "elapsed_sec": 0.0}

    # Basit / kalibrasyonsuz baseline modları (w8a8, w4a8, rtn_158) veya sentetik kalibrasyon
    fast_no_calib = method in ("w8a8", "w4a8", "rtn_158") or (not use_real_calib) or (not calib_inputs)
    blocks = _find_transformer_blocks(model)

    if blocks is None or fast_no_calib:
        rng = torch.Generator().manual_seed(seed)
        if fast_no_calib and method in ("w8a8", "w4a8", "rtn_158"):
            targets = [
                name
                for name, mod in model.named_modules()
                if isinstance(mod, nn.Linear) and (cfg.quantize_lm_head or "lm_head" not in name)
            ]
            for name in targets:
                mod = dict(model.named_modules())[name]
                qmod = quantize_linear_module(mod, cfg, H_raw=None, X_sample=None)
                _replace_child_module(model, name, qmod)
            return {
                "method": method,
                "layers_quantized": len(targets),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

        if blocks is None:
            res = _quantize_sequential_generic(
                model, calib_inputs or [], cfg, use_real_calib=use_real_calib, max_sample_rows=max_sample_rows, seed=seed
            )
            res["method"] = method
            res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
            return res

        # Legacy sentetik kalibrasyon modu (Transformer üzerinde gerçek olmayan Gaussian gürültü)
        targets = [
            name
            for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and (cfg.quantize_lm_head or "lm_head" not in name)
        ]
        for name in targets:
            mod = dict(model.named_modules())[name]
            in_f = mod.in_features
            x_syn = torch.randn((128, in_f), generator=rng, dtype=torch.float32)
            h_syn = (2.0 / 128.0) * (x_syn.double().T @ x_syn.double())
            qmod = quantize_linear_module(mod, cfg, H_raw=h_syn, X_sample=x_syn)
            _replace_child_module(model, name, qmod)
        return {
            "method": method,
            "layers_quantized": len(targets),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    # Transformer blok-blok gerçek aktivasyon akışı (düşük RAM + sıralı hata telafisi)
    captured_batches: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _capture_first_block(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        args_cloned = tuple(a.detach().clone() if isinstance(a, torch.Tensor) else a for a in args)
        kwargs_cloned: dict[str, Any] = {}
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                kwargs_cloned[k] = v.detach().clone()
            elif isinstance(v, tuple):
                kwargs_cloned[k] = tuple(t.detach().clone() if isinstance(t, torch.Tensor) else t for t in v)
            else:
                kwargs_cloned[k] = v
        captured_batches.append((args_cloned, kwargs_cloned))
        raise _CaptureStop()

    hook = blocks[0].register_forward_pre_hook(_capture_first_block, with_kwargs=True)
    try:
        with torch.no_grad():
            for batch in calib_inputs:
                try:
                    if isinstance(batch, dict):
                        call_kw = dict(batch)
                        if "use_cache" not in call_kw:
                            call_kw["use_cache"] = False
                        model(**call_kw)
                    else:
                        model(batch, use_cache=False)
                except _CaptureStop:
                    pass
    finally:
        hook.remove()

    layers_quantized = 0
    for b_idx, block in enumerate(blocks):
        linear_names = [n for n, m in block.named_modules() if isinstance(m, nn.Linear)]
        if not linear_names:
            continue

        h_mats, x_samples, _ = _accumulate_block_hessians(
            block, captured_batches, linear_names, max_sample_rows=max_sample_rows
        )

        for l_name in linear_names:
            mod = dict(block.named_modules())[l_name]
            qmod = quantize_linear_module(
                mod,
                cfg,
                H_raw=h_mats.get(l_name),
                X_sample=x_samples.get(l_name),
            )
            _replace_child_module(block, l_name, qmod)
            layers_quantized += 1

        del h_mats, x_samples

        # Bir sonraki blok için gizli durumları kuantalanmış bloktan geçirerek ilerlet
        if b_idx + 1 < len(blocks):
            next_batches: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
            with torch.no_grad():
                for args, kwargs in captured_batches:
                    out = block(*args, **kwargs)
                    hidden_next = out[0] if isinstance(out, tuple) else out
                    hidden_next = hidden_next.detach()
                    if len(args) > 0:
                        new_args = (hidden_next,) + args[1:]
                        new_kw = kwargs
                    else:
                        new_args = args
                        new_kw = dict(kwargs)
                        new_kw["hidden_states"] = hidden_next
                    next_batches.append((new_args, new_kw))
            captured_batches = next_batches

        gc.collect()

    del captured_batches

    # Opsiyonel: lm_head ablazyonu istendiyse onu da son çıkıştan kalibre et
    if cfg.quantize_lm_head and hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        buf_lm: list[torch.Tensor] = []

        def _cap_lm(_m: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
            buf_lm.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())

        h_lm = model.lm_head.register_forward_hook(_cap_lm)
        try:
            with torch.no_grad():
                for batch in calib_inputs[:8]:
                    if isinstance(batch, dict):
                        model(**batch)
                    else:
                        model(batch)
        finally:
            h_lm.remove()

        x_lm = torch.cat(buf_lm, dim=0) if buf_lm else torch.randn((128, model.lm_head.in_features))
        h_raw_lm = (2.0 / float(max(1, x_lm.shape[0]))) * (x_lm.double().T @ x_lm.double())
        q_lm = quantize_linear_module(
            model.lm_head, cfg, H_raw=h_raw_lm, X_sample=x_lm[:max_sample_rows]
        )
        model.lm_head = q_lm
        layers_quantized += 1

    return {
        "method": method,
        "layers_quantized": layers_quantized,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
