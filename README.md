# faiss-zig

Vector similarity search written in plain Zig: you give it vectors, it returns the nearest ones. No C++ or BLAS to build, only libc.

It is a small, readable take on the core of [FAISS](https://github.com/facebookresearch/faiss), useful if you want search inside a Zig program or want to see how the four common index types work. For production scale, GPUs or disk-backed indexes, use FAISS.

## Run it

With Zig 0.16.0:

```sh
git clone https://github.com/SMC17/faiss-zig && cd faiss-zig
zig build test     # 76/76, includes SIMD vs scalar agreement
zig build search   # nearest-neighbour demo on synthetic data
```

## Pick an index

| Index | How it finds neighbours | Trade | Metrics |
| --- | --- | --- | --- |
| `FlatIndex` | Compares against every vector, SIMD and multi-threaded | Exact, cost grows with size | L2, inner product, cosine |
| `IndexHNSW` | Walks a layered neighbour graph | Fast, approximate, more memory | L2 |
| `IndexIVFFlat` | Clusters, then scans only the closest clusters | Fast, approximate, needs training | L2 |
| `IndexIVFPQ` | Clusters and stores compressed codes | Smallest, lowest recall | L2 |

Start with `FlatIndex`. It is also the ground truth you measure the others against. Always read a speed or compression number for an approximate index next to its recall.

## Quickstart

```zig
const std = @import("std");
const faiss = @import("faiss");

pub fn main() !void {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var idx = faiss.FlatIndex.init(alloc, 128, .l2_squared);
    defer idx.deinit();

    var v: [128]f32 = undefined;
    // ... fill v ...
    _ = try idx.add(&v);

    var query: [128]f32 = undefined;
    const hits = try idx.search(alloc, &query, 10);
    defer alloc.free(hits);

    for (hits) |h| std.debug.print("id={d} score={d:.4}\n", .{ h.id, h.score });
}
```

## Measure it yourself

```sh
zig build bench        # flat index throughput
zig build bench-simd   # SIMD vs scalar at several dimensions
```

`bench/` also has Python scripts that compare against `faiss-cpu`. Older results are kept in [docs/benchmarks-historical.md](docs/benchmarks-historical.md).

## Not yet

Cosine and inner product for the approximate indexes, OPQ, k-means++, parallel training, saving an index to disk, GPU.

## More

[Status](STATUS.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md) · License: AGPL-3.0-or-later
