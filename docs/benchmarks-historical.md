# Earlier measurements

Recorded at earlier versions and not re-run on the current commit. Treat them as history, not as a claim about today's code. The setup is one x86_64 Linux machine; the comparison calls faiss-cpu through its Python wrapper.

| Index family | Module          | Default config             | Headline @ N=10K D=128                                    |
|--------------|-----------------|----------------------------|-----------------------------------------------------------|
| Flat         | `FlatIndex`     | L2 / IP / cosine, SIMD     | 378 µs/q, 2,640 q/s, ground truth                          |
| HNSW         | `IndexHNSW`     | M=16, efC=200, efS=100     | 70%+ top-10 recall vs Flat                                |
| IVFFlat      | `IndexIVFFlat`  | nlist=100, nprobe=10       | 208 µs/q, 4,801 q/s, **12.6x vs Flat**                    |
| IVFPQ        | `IndexIVFPQ`    | nlist=100, nprobe=10, M=8  | 522 µs/q, 1,915 q/s, **5.06x vs Flat, 16.94x mem-compression** |

Head-to-head against `faiss-cpu` (Python wrapper of
`facebookresearch/faiss`) on N=10000, D=128, K=10, Q=100, L2:

| Implementation                                    | ns/query | queries/sec | vs faiss-cpu  |
|---------------------------------------------------|---------:|------------:|--------------:|
| `faiss-cpu` 1.13.2 (C++ + AVX-2 + multi-thread)   | ~510,000 | ~1,960      | 1.00x (ref)   |
| **faiss-zig v0.7** (Zig + `@Vector` + 4 threads)  | **~378,000** | **~2,640** | **~1.34x faster** |
| faiss-zig v0.2 (Zig + `@Vector` + 4 threads)      | ~772,000 | ~1,295      | ~1.5x slower  |
| faiss-zig v0.0.1 (Zig scalar + 1 thread)          | ~22,900,000 | ~44      | ~45x slower   |

Versions are the FlatIndex baselines; HNSW/IVFFlat/IVFPQ since
v0.2 add approximate-index speedups *on top* of the v0.2 Flat number.

## SIMD-vs-scalar distance loop

Inner-loop distance throughput (no Index overhead, median of 3
trials, N=100K vectors per dim, single thread):

| Dim  | SIMD `@Vector(8, f32)` | Scalar reduction | Ratio |
|------|------------------------|------------------|-------|
| 16   | 7 ns/dist              | 16 ns/dist       | 2.3x  |
| 64   | 23 ns/dist             | 103 ns/dist      | 4.5x  |
| 128  | 49 ns/dist             | 239 ns/dist      | 4.9x  |
| 256  | 89 ns/dist             | 489 ns/dist      | 5.5x  |
| 512  | 169 ns/dist            | 1,024 ns/dist    | 6.1x  |
| 1024 | 362 ns/dist            | 2,148 ns/dist    | 5.9x  |

The scalar loop is also `ReleaseFast` Zig — the win comes from
`@Vector(8, f32)` letting LLVM emit 8 parallel f32 accumulators
that the strict single-accumulator scalar reduction can't.

