from __future__ import annotations

import os
import re
from pathlib import Path


def _sanitize_guard(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_]", "_", path.name.upper())
    if not stem or stem[0].isdigit():
        stem = "NODUS_" + stem
    return f"NODUS_GEN_{stem}"


def generate_c_model_header(
    nodus_bin_path: str | os.PathLike[str],
    arena_plan: dict,
    out_header_path: str | os.PathLike[str],
    symbol_prefix: str = "nodus",
) -> dict[str, int]:
    """
    .nodus ikili dosyasını okuyup doğrudan MCU Flash (.rodata) belleğine gömülebilen
    taşınabilir C99 .h başlık dosyasını (NODUS_ARENA_SIZE, tampon offset'leri ve
    const uint8_t ağırlık dizisi) üretir.
    """
    bin_path = Path(nodus_bin_path)
    out_path = Path(out_header_path)

    nodus_bin_data = bin_path.read_bytes()
    if not nodus_bin_data:
        raise ValueError(f".nodus dosyası boş: {bin_path}")

    if "total_bytes" not in arena_plan:
        raise KeyError("arena_plan sözlüğü 'total_bytes' anahtarını içermelidir.")

    arena_size = int(arena_plan["total_bytes"])
    flash_size = len(nodus_bin_data)
    guard = _sanitize_guard(out_path)
    prefix_upper = symbol_prefix.upper()

    hex_lines: list[str] = []
    for i in range(0, flash_size, 16):
        chunk = nodus_bin_data[i : i + 16]
        hex_lines.append("    " + ", ".join(f"0x{b:02X}u" for b in chunk))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"#ifndef {guard}\n")
        f.write(f"#define {guard}\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write("/* Nodus Compiler tarafından otomatik üretilmiştir (C99 / malloc-free) */\n")
        f.write(f"#define {prefix_upper}_ARENA_SIZE    {arena_size}u\n")
        f.write(f"#define {prefix_upper}_FLASH_SIZE    {flash_size}u\n")
        if arena_plan.get("mode") == "paged_streaming_v5":
            f.write(f"#define {prefix_upper}_PAGED_MODE    1u\n")
            f.write(f"#define {prefix_upper}_PAGED_SRAM_SIZE   {arena_size}u\n")
            f.write(f"#define {prefix_upper}_WEIGHT_SLAB_SIZE  {int(arena_plan.get('weight_slab_bytes', 4096))}u\n")
            f.write(f"#define {prefix_upper}_MAX_SEQ_LEN       {int(arena_plan.get('max_seq_len', 128))}u\n\n")
        else:
            f.write(f"#define {prefix_upper}_OFFSET_X      {int(arena_plan.get('x', 0))}u\n")
            f.write(f"#define {prefix_upper}_OFFSET_XB     {int(arena_plan.get('xb', 0))}u\n")
            f.write(f"#define {prefix_upper}_OFFSET_HB     {int(arena_plan.get('hb', 0))}u\n")
            f.write(f"#define {prefix_upper}_OFFSET_XQ     {int(arena_plan.get('xq', 0))}u\n")
            f.write(f"#define {prefix_upper}_OFFSET_LOGITS {int(arena_plan.get('logits', 0))}u\n\n")
        f.write(f"static const uint8_t {symbol_prefix}_weights_flash[{prefix_upper}_FLASH_SIZE] = {{\n")
        f.write(",\n".join(hex_lines))
        f.write("\n};\n\n")
        f.write(f"#endif /* {guard} */\n")

    return {"arena_bytes": arena_size, "flash_bytes": flash_size}
