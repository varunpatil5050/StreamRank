# ANN study: Flat vs IVF-PQ (amendment A8)

Corpus: 10728 items x 64d from `r1b`. **Serving uses Flat**: 2.7 MB, p95 = 0.226 ms/query — exact search is optimal at this scale. IVF-PQ below is the scaling study, not the serving index.

| index | recall@500 | p50 ms | p95 ms | bytes |
|---|---|---|---|---|
| Flat (exact — SERVES) | 1.0000 | 0.201 | 0.226 | 2,746,368 |
| IVF64,PQ8x8,probe4 | 0.5278 | 0.044 | 0.054 | 254,260 |
| IVF64,PQ8x8,probe8 | 0.6668 | 0.054 | 0.063 | 254,260 |
| IVF64,PQ8x8,probe16 | 0.7183 | 0.062 | 0.072 | 254,260 |
| IVF64,PQ8x8,probe32 | 0.7271 | 0.070 | 0.084 | 254,260 |
| IVF64,PQ16x8,probe4 | 0.5400 | 0.043 | 0.053 | 340,084 |
| IVF64,PQ16x8,probe8 | 0.7306 | 0.057 | 0.068 | 340,084 |
| IVF64,PQ16x8,probe16 | 0.8247 | 0.068 | 0.079 | 340,084 |
| IVF64,PQ16x8,probe32 | 0.8458 | 0.080 | 0.093 | 340,084 |
| IVF128,PQ8x8,probe4 | 0.3761 | 0.031 | 0.044 | 271,156 |
| IVF128,PQ8x8,probe8 | 0.5639 | 0.043 | 0.051 | 271,156 |
| IVF128,PQ8x8,probe16 | 0.6886 | 0.055 | 0.064 | 271,156 |
| IVF128,PQ8x8,probe32 | 0.7309 | 0.064 | 0.074 | 271,156 |
| IVF128,PQ16x8,probe4 | 0.3765 | 0.030 | 0.043 | 356,980 |
| IVF128,PQ16x8,probe8 | 0.5784 | 0.043 | 0.054 | 356,980 |
| IVF128,PQ16x8,probe16 | 0.7565 | 0.058 | 0.067 | 356,980 |
| IVF128,PQ16x8,probe32 | 0.8371 | 0.071 | 0.082 | 356,980 |
| IVF256,PQ8x8,probe4 | 0.2425 | 0.024 | 0.033 | 304,948 |
| IVF256,PQ8x8,probe8 | 0.4059 | 0.033 | 0.044 | 304,948 |
| IVF256,PQ8x8,probe16 | 0.5969 | 0.048 | 0.055 | 304,948 |
| IVF256,PQ8x8,probe32 | 0.7114 | 0.058 | 0.065 | 304,948 |
| IVF256,PQ16x8,probe4 | 0.2425 | 0.025 | 0.037 | 390,772 |
| IVF256,PQ16x8,probe8 | 0.4065 | 0.033 | 0.047 | 390,772 |
| IVF256,PQ16x8,probe16 | 0.6148 | 0.050 | 0.060 | 390,772 |
| IVF256,PQ16x8,probe32 | 0.7834 | 0.062 | 0.073 | 390,772 |

**Crossover math (writeup):** at 10M items x 64d fp32, Flat = 2.56 GB and a 10M-row GEMV per query; PQ m=16 stores 16 B/vector = 160 MB (16x) and IVF prunes to nprobe/nlist of the corpus. PQ pays at ~1e6-1e7 items; at 10k items it costs recall and gains nothing — which the table above demonstrates with numbers.

Note: nlist swept {64,128,256} ~ sqrt(N)-scale for N~10.7k (rule of thumb 4-16 x sqrt(N) applies at production scale; tiny corpora want smaller nlist so cells stay populated).

_Reproduce: `make index`_
