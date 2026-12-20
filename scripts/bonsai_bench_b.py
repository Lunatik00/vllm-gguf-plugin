# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark de la variante B (Marlin int4 g64) frente a la GEMM bf16 densa de torch.

Mide con grafos CUDA (sin coste de lanzamiento de Python) el tiempo por llamada de:
- ``Nucleo.multiplicar`` de B con x bf16 (incluye x->fp16 y salida->bf16);
- la GEMM de Marlin sola (x ya fp16, salida fp16);
- ``x @ W.T`` con W bf16 densa (cuBLAS).
Los pesos Q2_0 son aleatorios (la velocidad no depende de los valores).

    python3 scripts/bonsai_bench_b.py [--salida tabla.md]
"""

from __future__ import annotations

import argparse
import statistics
import subprocess

import torch

from vllm_gguf_plugin.bonsai import q2_0
from vllm_gguf_plugin.bonsai import linear_marlin as lm
from vllm_gguf_plugin.bonsai.nucleo import PesosQ2_0

FORMAS = [
    ("in_proj_qkv GDN", 5120, 10240),
    ("in_proj_qkvz GDN", 5120, 16384),
    ("gate_up", 5120, 34816),
    ("down", 17408, 5120),
    ("out_proj / o_proj", 6144, 5120),
    ("lm_head", 5120, 248320),
]
MS = (1, 16, 128, 2048)


def crudo_aleatorio(n: int, k: int, g: torch.Generator) -> torch.Tensor:
    nb = k // q2_0.BLOQUE
    b = torch.randint(0, 256, (n, nb, q2_0.BYTES), dtype=torch.uint8, device="cuda", generator=g)
    d = (torch.rand(n, nb, device="cuda", generator=g) * 0.02 + 0.001).half()
    b[..., :2] = d.unsqueeze(-1).view(torch.uint8)
    return b.view(n, nb * q2_0.BYTES)


def medir(f, repeticiones: int = 20, rondas: int = 7) -> float:
    """µs por llamada (mediana de rondas), con la llamada capturada en un grafo CUDA."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            f()
    torch.cuda.current_stream().wait_stream(s)
    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo):
        for _ in range(repeticiones):
            f()
    grafo.replay()
    torch.cuda.synchronize()
    tiempos = []
    for _ in range(rondas):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        grafo.replay()
        b.record()
        b.synchronize()
        tiempos.append(a.elapsed_time(b) * 1000 / repeticiones)
    del grafo
    return statistics.median(tiempos)


class _Capa(torch.nn.Module):
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida")
    args = ap.parse_args()
    g = torch.Generator(device="cuda").manual_seed(0)
    procesos = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    filas = [
        f"GPU: {torch.cuda.get_device_name()}, torch {torch.__version__}",
        f"Procesos de cómputo visibles en nvidia-smi al empezar: {procesos or '(ninguno visible desde el contenedor)'}",
        "",
        "| capa | k→n | m | B multiplicar (µs) | Marlin fp16 solo (µs) | bf16 denso torch (µs) | denso / B |",
        "|---|---|---|---|---|---|---|",
    ]
    print("\n".join(filas), flush=True)
    nucleo = lm.Nucleo()
    for nombre, k, n in FORMAS:
        capa = _Capa()
        crudo = crudo_aleatorio(n, k, g)
        capa.weight = torch.nn.Parameter(crudo, requires_grad=False)
        nucleo.preparar(capa, PesosQ2_0(crudo=capa.weight.data, n=n, k=k))
        del crudo
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g)
        for m in MS:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
            x16 = x.half()
            t_b = medir(lambda: nucleo.multiplicar(capa, x))
            t_m = medir(lambda: nucleo.multiplicar(capa, x16))
            t_d = medir(lambda: x @ w.T)
            fila = f"| {nombre} | {k}→{n} | {m} | {t_b:.1f} | {t_m:.1f} | {t_d:.1f} | {t_d / t_b:.2f}× |"
            filas.append(fila)
            print(fila, flush=True)
        del w, capa
        torch.cuda.empty_cache()
    if args.salida:
        with open(args.salida, "w") as f:
            f.write("\n".join(filas) + "\n")


if __name__ == "__main__":
    main()
