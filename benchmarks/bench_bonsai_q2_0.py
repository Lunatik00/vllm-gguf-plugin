# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark de la variante A (Q2_0 Triton) contra la GEMM bf16 densa de torch.

    python3 benchmarks/bench_bonsai_q2_0.py [--m 1,16,128,2048] [--formas qkvz,...]

Pesos aleatorios con el formato de Q2_0 (el tiempo no depende de los valores). Mide
con grafos CUDA (triton.testing.do_bench_cudagraph) para quitar el costo de lanzar.
Imprime una tabla Markdown: µs por llamada y aceleración frente a bf16.
"""

import argparse

import torch
from triton.testing import do_bench_cudagraph

from vllm_gguf_plugin.bonsai.linear_q2_0 import q2_0_mm, reempaquetar

FORMAS = {
    "in_proj_qkvz 5120→10240": (10240, 5120),
    "gate_up 5120→17408x2": (34816, 5120),
    "down 17408→5120": (5120, 17408),
    "o/out 6144→5120": (5120, 6144),
    "lm_head 5120→248320": (248320, 5120),
}


def crudo_aleatorio(n, k, gen):
    nb = k // 64
    d = (torch.rand(n, nb, generator=gen, device="cuda") * 0.02).half()
    qs = torch.randint(0, 256, (n, nb, 16), generator=gen, device="cuda", dtype=torch.int32)
    return torch.cat([d.view(torch.uint8).view(n, nb, 2), qs.to(torch.uint8)], -1).reshape(n, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default="1,16,128,2048")
    ap.add_argument("--rep", type=int, default=200)
    a = ap.parse_args()
    ms = [int(v) for v in a.m.split(",")]
    gen = torch.Generator(device="cuda").manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()}")
    print("| forma | m | Q2_0 A (µs) | bf16 torch (µs) | A / bf16 | A GB/s | A TFLOP/s |")
    print("|---|---|---|---|---|---|---|")
    for nombre, (n, k) in FORMAS.items():
        qw, d = reempaquetar(crudo_aleatorio(n, k, gen))
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        for m in ms:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
            ta = do_bench_cudagraph(lambda: q2_0_mm(x, qw, d), rep=a.rep) * 1e3
            tb = do_bench_cudagraph(lambda: x @ w.T, rep=a.rep) * 1e3
            bytes_a = qw.numel() * 4 + d.numel() * 2 + 2 * m * (k + n)
            flops = 2 * m * n * k
            print(
                f"| {nombre} | {m} | {ta:.1f} | {tb:.1f} | {tb / ta:.2f}x | "
                f"{bytes_a / ta / 1e3:.0f} | {flops / ta / 1e6:.1f} |",
                flush=True,
            )
        del w, qw, d
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
