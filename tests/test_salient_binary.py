from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from backend.bit_packer import export_nodus_binary, FORMAT_VERSION_V4
from compiler import CompileConfig, compile_model_ir
from frontend.ir import LayerIR, ModelIR, TensorIR
from simulator.bit_accurate import NodusSimulator, load_nodus_binary

ROOT = Path(__file__).resolve().parents[1]


def make_model():
    rng = np.random.default_rng(51)
    def tensor(name, shape):
        return TensorIR(name, rng.integers(-1, 2, size=shape, dtype=np.int8),
                        scale=np.array([[0.2, 0.4], [0.3, 0.1], [0.5, 0.25]], dtype=np.float32))
    layer = LayerIR(0, "linear", tensor("w", (3, 8)), 8, 3, hadamard_block_size=4,
                    group_size=4, bias=TensorIR("b", np.array([0.1, -0.2, 0.3], dtype=np.float32)),
                    salient_indices=np.array([1, 3, 6], dtype=np.int32),
                    residual_weights=rng.integers(-1, 2, size=(3, 3), dtype=np.int8),
                    residual_scales=np.array([0.07, 0.12, 0.09], dtype=np.float32))
    layer.smooth_scales = np.linspace(0.5, 2.0, 8, dtype=np.float32)
    return ModelIR("test", 8, 8, 1, 1, 3, 8, [layer])


class SalientBinaryTests(unittest.TestCase):
    def test_roundtrip_and_c_runtime(self):
        model = make_model()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            binary = tmp / "model.nodus"
            export_nodus_binary(model, binary)
            loaded = load_nodus_binary(binary)
            self.assertEqual(loaded.version, FORMAT_VERSION_V4)
            layer = loaded.layers[0]
            np.testing.assert_array_equal(layer.salient_indices, model.layers[0].salient_indices)
            np.testing.assert_array_equal(layer.residual_scales, model.layers[0].residual_scales)
            sim = NodusSimulator(loaded)
            x = np.array([0.2, -1.0, 0.4, 0.8, -0.3, 0.7, 0.1, -0.6], dtype=np.float32)
            expected = sim.forward_layer(0, x)
            layer.salient_indices = None
            without = sim.forward_layer(0, x)
            self.assertGreater(float(np.max(np.abs(expected - without))), 1e-4)
            cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
            if cc is None:
                self.skipTest("C compiler unavailable")
            driver = tmp / "driver.c"
            driver.write_text(r"""
#include <stdio.h>
#include <stdlib.h>
#include "nodus_runtime.h"
int main(int argc, char **argv) {
    FILE *f;
    long size;
    unsigned char *buf;
    NodusModel model;
    float x[8] = {0.2f,-1.0f,0.4f,0.8f,-0.3f,0.7f,0.1f,-0.6f};
    float out[3], scratch[8];
    int8_t scratch_i8[8];
    int i;
    if (argc != 2 || !(f = fopen(argv[1], "rb"))) return 1;
    if (fseek(f, 0, SEEK_END) || (size = ftell(f)) <= 0 || fseek(f, 0, SEEK_SET)) return 2;
    buf = (unsigned char*)malloc((size_t)size);
    if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size) return 3;
    fclose(f);
    if (nodus_init(&model, buf) || nodus_layer_forward(&model, 0, out, x, scratch, scratch_i8)) return 4;
    for (i = 0; i < 3; ++i) printf("%.9g\n", out[i]);
    free(buf);
    return 0;
}
""")
            exe = tmp / "driver"
            subprocess.run([cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            "-I" + str(ROOT / "runtime_c"), str(ROOT / "runtime_c/nodus_runtime.c"),
                            str(driver), "-o", str(exe)], check=True, capture_output=True)
            result = subprocess.run([str(exe), str(binary)], check=True, capture_output=True, text=True)
            np.testing.assert_allclose(np.fromstring(result.stdout, sep=" "), expected, atol=1e-6, rtol=1e-6)

    def test_compiler_exports_selected_residual(self):
        rng = np.random.default_rng(77)
        weights = rng.standard_normal((32, 128)).astype(np.float32) * 0.25
        weights[:, :64] *= 15
        layer = LayerIR(0, "linear", TensorIR("w", weights), 128, 32)
        model = ModelIR("test", 128, 128, 1, 1, 32, 128, [layer])
        with tempfile.TemporaryDirectory() as tmp:
            report = compile_model_ir(model, tmp, CompileConfig(group_size=32, salient_ratio=0.125),
                                      rng.standard_normal((128, 128)))
            loaded = load_nodus_binary(report.nodus_bin_path)
            self.assertEqual(loaded.version, FORMAT_VERSION_V4)
            self.assertIsNotNone(loaded.layers[0].salient_indices)
            self.assertEqual(loaded.layers[0].salient_indices.size, 16)


if __name__ == "__main__":
    unittest.main()
