# The polynomial P-1 stage 2

The second stage 2 back end (`src/Stage2Poly.cpp`, `src/Pm1Poly.{h,cpp}`, `src/cl/polymult.cl`, `src/cl/polytangle.cl`): one fixed
polynomial of the stage 1 residue's powers, evaluated at a geometric progression of points by cyclic convolutions in GPU memory, as
mprime's `pm1_polymult` (Montgomery-Kruppa).  The paired "n^2" stage 2 (`docs/pm1.md`) is the other back end; one planner
(`Pm1Bounds.cpp`, `chooseStage2Any`) compares the two.

## Use

- By default (`-use STAGE2_POLY=1`) each stage 2 prices both forms at its start, from the exponent, the bounds and the GPU memory
  free then (a calculation with the cost model, not a benchmark), and runs the cheaper.  `-use STAGE2_POLY=0`:  always the paired
  form.  `-use STAGE2_POLY=2`:  always the polynomial form.
- A savefile of this stage 2 decides the form on a restart (each form starts over on the other's savefile, so a restart with other
  free memory must not switch).  When the polynomial form is chosen and then declines (no NTT with the headroom, the allocation
  fails), the paired form runs.
- `Pfactor=` bounds take the polynomial form into account (`Stage2Poly::room` reports the room):  with much GPU memory they come
  out higher (B2 several times larger).
- The log lines to look for: `Stage 2 form: ...` (the choice), `Stage 2 polynomial estimate` (room), `Stage 2 polynomial B1=...
  on <fft>: D=... m=... F=... P=...` (the plan), `Stage 2 polynomial of degree m built`, `Stage 2 timing: the first 4 windows ...
  took ...s each, ... us/mul`, and `Stage 2 done`.
- A savefile of a polynomial stage 2 has `plan` = 100 and `M` = F.
- OpenCL and CUDA:  the slots are views (`clCreateSubBuffer`; in the CUDA build a device pointer into the parent) of a few large
  chunk buffers.  Metal builds run the paired form.

## The method, briefly

`src/Pm1Poly.h` has the derivation. With x the stage 1 residue and D even, a prime q of (B1, B2] is q = kD - u for one k and one u
in (0, D) coprime to D. f(X) = prod over such u of (X - x^u) has phi(D) roots in pairs u, D - u, so G(X) = f(x^(D/2) X) is palindromic
of degree 2m, m = phi(D)/2, with coefficients p_t = p_(-t). Scaling them by powers of sigma = x^D turns the evaluation
f(x^(kD)) at the points k into a correlation of c_t = p_t sigma^((m^2 - t^2)/2) with the chirp w_i = sigma^(i(i-1)/2):

    R_k = sum over t of c_t w_(t+k) = (a power of x) * f(x^(kD))

The power of x is a unit, invisible to the GCD, so nothing is ever inverted (mprime's form uses x^u + x^-u and needs x^-1).  The
chirp is built by two multiplications per value (w_(i+1) = w_i d_i, d_(i+1) = d_i sigma) and kept in a ring of F slots; one cyclic
convolution of length F >= 2m + P of the ring with c gives P = F - 2m consecutive R_k.  The plan (`planPoly`): D from the paired
stage 2's list plus a few larger ones, F = 2^a 3^b 5^c (b, c <= 2; 5 only for GF(M61^2), GF(M31^2) has no 5th root of unity).

### Where the data lives: the diagonal form

A slot is one transformed residue ("Low" form, the output of `fftHin`, the second operand of `tailMul`).  The product of two residues
is not the element-wise product of their Low forms: the tail kernel pairs each element with the mirror element of the partner line and
multiplies the pair in GF(p^2)[y]/(y^2 + t^2) with a twiddle t^2 per pair (`pairMul` in `tailmul.cl`).  `polytangle.cl` converts a Low
buffer in place to the "diagonal" form d1 = a' + s b', d2 = a' - s b' (a' = a + conj b, b' = a - conj b, s^2 = -t^2), in which that
product is element by element, and back.  The two unpaired elements (line 0, element 0: the DC pair of two real values, and its
self-paired partner) are handled apart; the convolution kernel treats the DC pair's two real values as two "virtual positions" 0 and 1.
The form is scaled so that the diagonal form of 1 is 1 in every element; `Stage2Poly.cpp` measures the scale from the Low form of 1
at start-up (`tangleSetup`) and checks: the form of 1 is 1 and comes back; the form of x comes back and is the same in a slot as in a
plain buffer; the convolution of length 1 of D(x) and D(x^3), normalised, is x^4; the convolution of length 2 of D(x) + D(x^3) X and
D(x^2)(1 + X) gives x^3 + x^5 twice (`tangleProductOK`).  Any failure declines stage 2 with an `EE` line naming the check.

The pairs' s are generated on the host from the same root of unity as the tail's twiddle tables (`TrigBufCache.cpp`,
`root_one(W*M*H)`; s = w2^(line + H(me + e G_H) + ND/2), w2 of order 2 ND).  **Only the stock (non-PFA) shapes**: the PFA tail
pairs lines across rows (`TAIL_PARTNER`, `pfaTailTrigIndex`), which `polytangle.cl` does not follow; `fftFor`/`qualifies` skip PFA
shapes.  Only the pure NTT types FFT61 (type 3) and FFT3161 (type 1): floating-point transforms have no exact convolution of sums.

### Headroom

A convolution sums 2m + 1 products before the carry, so the words of a sum are larger than one product's: the FFT needs headroom
below its maximum bits per word.  `headroom(m) = log2(2m + 1)/4 + 0.25` bits (`Stage2Poly.cpp`) is the rule: half of log2(2m+1)
bits on the value (the sum of 2m + 1 terms of independent sign grows as the square root), and 0.25 bits of margin.  It is a hard
guard; exponents at the edge of it (up to 40M, m up to 240) pass the oracle.  When stage 1's FFT does not qualify, stage 2 makes
its own `Gpu` on the smallest qualifying NTT shape (`fftFor`); `Stage2Poly::room` sizes the slots and prices the multiplications
from that shape (the NTT sizes in between have PFA middles, so it is often the next power of two).

## Performance

Stage 2 time of the polynomial form against the paired form, the same bounds (60M: B1 175000, B2 5M; 135M: B1 400000, B2 2.5M),
by GPU memory allowed (`-maxAlloc`); below 1 the polynomial form is faster.  Stage 1 on the untuned FP32+M31+M61 shape, so the
polynomial form runs on its own NTT, 1.45 times larger.

| GPU | 60M: 2 GB | 3 GB | 4 GB | 6 GB | 20 GB | 135M: 4 GB | 6 GB | 8 GB | 12 GB | 20 GB |
|---|---|---|---|---|---|---|---|---|---|---|
| RTX 3090 | 1.77 | 0.83 | 0.79 | 0.54 | 0.54 | 2.50 | 0.87 | 0.80 | 0.62 | 0.55 |
| RTX 4090 | 2.09 | 0.90 | 0.87 | 0.65 | 0.55 | 2.59 | 1.06 | 0.93 | 0.71 | 0.61 |
| RTX 5090 | 1.90 | 0.84 | 0.77 | 0.57 | 0.52 | 2.72 | 1.05 | 0.90 | 0.66 | 0.59 |
| A100 | 1.80 | 0.83 | 0.79 | 0.54 | 0.52 | 2.49 | 0.94 | 0.85 | 0.68 | 0.58 |
| RX 7900 XTX | 2.57 | 0.74 | 0.75 | 0.70 | 0.49 | 4.26 | 1.16 | 0.75 | 0.69 | 0.48 |

The crossover is between 2 and 3 GB at 60M and at 6 to 8 GB at 135M, and it rises with the exponent.  With ample memory the
polynomial form takes about half the time.  Below the crossover it is much slower (to 9 times at 2 GB, 135M:  F = 9, one point per
window), and the planner keeps the paired form there:  it chose the faster form at 79 of 82 measured points, the three others at
135M and 6 GB, where the two forms are within 5-16%.  The NVIDIA figures are OpenCL; the CUDA build is a little faster (RTX 5090,
60M, 16 GB:  11 s against the paired form's 26 s, OpenCL 13 s).

The cost model (`Pm1Bounds.cpp`):  in multiplications of the polynomial's NTT, which `PolyRoom::mulCost` converts to stage 1's,
`POLY_POINT` = `POLY_CHIRP` = 2.2, `POLY_WINDOW` = 1.4, `POLY_ARITH` = 1.1 with a radix 3 or 5 pass weighted 3 times a radix 2 pass
of the same log2 length (`POLY_ARITH35`), `POLY_TOUCH` = 0.055:  4.7% rms over 50 runs on the NVIDIA cards.

## Verified

- The GMP oracle (`check_poly acc`:  the accumulator equals the product of the points computed from their meaning, and every prime
  of (B1, B2] is covered) at 256K words on FFT61 and FFT3161, radix 2, 3 and 5 convolutions, the planner's choices, several chunk
  buffers, a real stage 1 residue, and a resume from a savefile; at full size at the edge of the headroom rule:  p = 20183873 on
  1:256:4:256 (38.5 bpw), p = 39957971 on 1:256:8:256 (D=330, F=96), p = 11299997 on 3:256:4:256 (D=2310, m=240, F=512).
- OpenCL (AMD ROCm, NVIDIA, Intel, PoCL) and CUDA (the small oracle cases, several chunks, and p = 20183873 with an accumulator
  identical to OpenCL's for the same x, D and F).
- End to end from a worktodo line:  `Pminus1=1,2,60000013,-1,5000,1000000` finds both factors whose k has one prime in (B1, B2]
  (27940326053737, k = 2^2*3*19403, and 745844117599523801, k = 2^2*5^2*11*13*41*10601), as the paired form does.
- Stopped (`-iters`, SIGINT) and resumed:  the same accumulator as an uninterrupted run.

## Limitations and to do

1. **Kernel.**  The convolution's radix 3 and 5 passes take a generic path (`PGF a[5], y[5]` indexed at run time, r^2 twiddle
   products), slow at small F, most on AMD:  on the XTX at 135M, 18 ms a window for F = 9 and 64 ms for F = 36 against 67 ms for
   F = 192.  Fixed radix 3 and 5 butterflies would move the crossover down; then refit `POLY_ARITH35`.
2. **AMD.**  The model is fitted to NVIDIA; the XTX's polynomial form is dearer at small F (above), about the same at large F.
3. **Exponents of 140M to 180M** (the current P-1 range):  the crossover is expected near 8-12 GB but was not measured.
4. **Running out of memory** (`PolyTooLarge`, the `bad_alloc` decline, then the paired form) and a real device allocation limit
   are untested.
5. **Relocation** of small primes (mprime) is not done; **PFA shapes** are declined; **FFT64/FP32 shapes** are declined.
6. `check_bounds polytable` prices the polynomial at `mulCost` 1 and the paired form's room, so it flatters the polynomial against
   what `Stage2Poly::room` gives the planner.

## Tests

- `test/pm1/run_poly.sh <prpll> <workdir> <device> <name> <p> <B1> <B2> <D> <F> <fft|-> <use|-> [random:<seed>|stage1]`: one
  polynomial stage 2 on the fault build (`make BIN=build-pm1faults CPPFLAGS=-DPRPLL_PM1_FAULTS`) against the oracle; D = F = 0
  lets the planner choose.
- `test/pm1/check_poly acc|identity|plan ...` (`make -C test/pm1 check_poly`, needs GMP).
- `test/pm1/check_bounds polytable`: the cost model's choices.
- `test/pm1/stage2.sh`:  with the default its end-to-end runs take whichever form is cheaper, and its oracle checks the form that
  ran (`check_poly` for the polynomial one); the resume tests (`-iters`, SIGINT) run once per form (`STAGE2_POLY` 0 and 2); the
  `Pfactor=` tests that compare with `check_bounds` run with `STAGE2_POLY=0` (`check_bounds` prices the paired form alone).

## Files

- `src/Pm1Poly.h/.cpp`: the plan and the exponents (shared with the oracle).
- `src/Stage2Poly.h/.cpp`: the run (`Stage2PolyRun`: slots, kernels, the polynomial's construction by a product tree, the ring,
  the windows, the checks) and `Stage2Poly::run/room/mode`.
- `src/cl/polymult.cl` + `polybody.cl`: the convolution kernel (one program per F, both fields) and `polyNegSum`.
- `src/cl/polytangle.cl` + `polytanglebody.cl`: the Low <-> diagonal form conversion, one program per field.
- `src/Pm1Bounds.cpp`: `polyEstimate`, `choosePoly`, `chooseStage2Any`, the constants.
- `src/Stage2.cpp`: the choice of form and the dispatch (`Stage2::run` hands over to `Stage2Poly::run`), the test harness entry.
- `src/clwrap.*`, `src/tinycl.h`, `src/Buffer.h`, `src/cuda/clwrap_cuda.cpp`: sub-buffer views, `getMaxAllocSize`,
  `getSubBufferAlign`.
