# Wavefront R2 profiles for CUDA

Use the focused tuner to choose settings for base-3 Mersenne PRP tests around 145M to 180M on an SM 12.0 GPU. The development machine was an RTX 5090. Results depend on the GPU, driver and compiler. Run it once per machine in a separate working directory, with no other GPU workload.

```sh
./prpll -cache -tune -use TUNE_PRESETS=2
./prpll
```

The second command uses the generated `tune.txt` and the assignments in the working directory. No manual kernel options are needed. Plain `-tune` still uses the general tuner. On other devices use the general tuner. Avoid copying a tuned file between devices or from the standalone R2 release.

## Selection

The search tests complete profiles on every applicable transform before it eliminates slower choices. The current settings for each transform enter the comparison too. Each candidate has a warm-up followed by three timings with the order varied. A replacement must win at least two comparisons and reduce median time by more than 0.1%. The tuner checks the winner again before writing the files.

* `tune-candidates.txt` lists the winner for every transform, including choices that a faster, longer transform can cover.
* `tune.txt` contains the selected rows in increasing order of cost and exponent limit. It also considers entries for other shapes from the previous tune file. Use a clean directory for a fresh comparison.

| Transform | Maximum exponent | Arithmetic |
| --- | ---: | --- |
| `4:512:6:512:202` | 157,426,416 | FP32, GF31 and GF61, with an optional small field |
| `2:512:9:512:202` | 161,906,336 | FP32 and GF61 |
| `1:512:8:512:202` | 165,507,232 | GF31 and GF61, upstream kernels |
| `4:512:7:512:202` | 183,419,296 | FP32, GF31 and GF61 |

## Reading a profile

`WAVEFRONT_R2=1` selects the R2 kernels for that row. The profile groups field layout, weights, middle-stage arithmetic, register limits, graph scheduling and L2 preferences. Keep these settings together. The compiler builds the usual kernels for rows without this flag.

For the first transform the tuner can run a second comparison at exponent 145,158,329. It preserves the full-range cost for transform selection. The optional `QR25=1` path replaces the 31-bit field by arithmetic modulo 19 × 2²¹ − 1 = 39,845,887 inside eligible PRP squarings. The 61-bit field and FP32 estimate remain. Standard arithmetic handles the check and checkpoint boundaries. Only exponents 144,967,297 through 146,000,000 can use this path. A `Q25_` prefix records a setting that differs from the full-range profile only in this interval. To disable it for a comparison, run with `-use QR25=0`.

## Checks

From the repository root, with Python 3 and GCC installed, run the arithmetic bounds and small-field checks.

```sh
python3 test/wavefront/bounds.py
python3 test/wavefront/check-small25.py .
```

For GPU validation use separate clean directories, the same starting seed, exponent, block size and iteration count, and compare the saved residues against a known-good build. Include a run outside the small-field interval on the first transform. Tuner timings alone do not verify production performance or proof generation.
