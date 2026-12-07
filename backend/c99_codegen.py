def generate_c_model_header(nodus_bin_path: str, arena_plan: dict, out_header_path: str) -> None:
    """
    .nodus ikili dosyasını okuyup doğrudan MCU Flash (.rodata) belleğine gömülebilen
    const uint8_t nodus_weights_flash[] dizisini ve ARENA_SIZE sabitini .h dosyasına yazar.
    """
    # TODO 1: nodus_bin_path dosyasını 'rb' modunda oku
    # TODO 2: Baytları 16'lı satırlar halinde hex formatında (0x4E, 0x4F, ...) biçimlendir
    # TODO 3: out_header_path içine #define NODUS_ARENA_SIZE ve const uint8_t dizisini yazdır
    pass