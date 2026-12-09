def generate_c_model_header(nodus_bin_path: str, arena_plan: dict, out_header_path: str) -> None:
    """
    .nodus ikili dosyasını okuyup doğrudan MCU Flash (.rodata) belleğine gömülebilen
    const uint8_t nodus_weights_flash[] dizisini ve ARENA_SIZE sabitini .h dosyasına yazar.
    """
    # TODO 1: nodus_bin_path dosyasını 'rb' modunda oku
    with open(nodus_bin_path, "rb") as f:
        nodus_bin_data = f.read()
    
    # TODO 2: Baytları 16'lı satırlar halinde hex formatında (0x4E, 0x4F, ...) biçimlendir
    hex_lines = []
    for i in range(0, len(nodus_bin_data), 16):
        line_bytes = nodus_bin_data[i:i+16]
        hex_line = ", ".join(f"0x{b:02X}" for b in line_bytes)
        hex_lines.append(hex_line)

    # TODO 3: out_header_path içine #define NODUS_ARENA_SIZE ve const uint8_t dizisini yazdır
    with open(out_header_path, "w") as f:
        f.write(f"#define NODUS_ARENA_SIZE {len(nodus_bin_data)}\n")
        f.write("const uint8_t nodus_weights_flash[] = {\n")
        f.write(",\n".join(hex_lines))
        f.write("\n};\n")