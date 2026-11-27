# Design: the √log N Fourier exponent — research track for OxiFFT

| | |
|---|---|
| **Status** | Proposal, 2026-11-27 |
| **Source** | *The logarithmic exponent of finite Fourier transforms*, OpenAI, preprint dated 2026-11-24, 41 pp. **Not peer-reviewed.** |
| **Scope** | `oxifft` (Phase 0 by-products) and a new `oxifft-research` crate (`publish = false`, Phases 1–2) |
| **Tracking** | `TODO.md` → "Research Track — √log N Fourier exponent" |
| **Reference scripts** | `scripts/research/` (Python ≥ 3.8, standard library only): exact re-checks of §3.1 and §9 |
| **Production FFT path** | **Unchanged.** Nothing in this document replaces or re-plans an existing solver. |

---

## 0. Summary

* The paper determines the gate complexity of finite abelian Fourier transforms up to a
  `(log N)^ε` factor. A linear circuit needs at least `c·N·√log N` gates, and
  `C_ε·N·(1 + log N)^{1/2+ε}` gates suffice. Both bounds hold per sample for `J` independent
  transforms, over every field in which `N` is invertible and that has the needed roots of
  unity. The same exponent, 1/2, governs formal polynomial multiplication over **every** field.
* If the proof is correct, this is a landmark in algebraic complexity. It gives a
  superlinear lower bound for the Fourier transform in the unrestricted linear-circuit model
  (arbitrary coefficients, intermediate reuse). Every earlier lower bound surveyed in the
  paper's §1.2 restricts the coefficients, the computation paths or the allowed operations.
  It also shows that the classical `N log N` is **not** the right exponent: the true answer is
  `N·(log N)^{1/2+o(1)}`.
* It does **not** make OxiFFT faster. The upper-bound construction is galactic (§3). Its
  stage-count saving alone first appears at `m = 2049` commuting queries, and one recursion
  level then needs arrays of at least `2^{4098}` entries. The production path stays
  `O(N log N)`.
* Plan:
  * **Phase 0** ships practical by-products in `oxifft`: a Walsh–Hadamard transform module, an
    inverse chirp-z transform built on the paper's Lemma 6.2, and Toeplitz helpers.
  * **Phase 1** builds an exact-arithmetic reference of the paper's Part II (Lemmas 4.2–4.4,
    Theorem 4.1, §5.1) together with a gate-counting linear-circuit IR. This lives in a
    `publish = false` crate.
  * **Phase 2** is speculative: fields beyond `F_p`, and toys for Part III.
  * **Part I** (the lower bound) is documentation only.
* Every golden test in §9 was re-derived and checked on 2026-11-27. The algebraic identities
  (Lemmas 4.2–4.4, Theorem 4.1, §5.1, Lemma 6.2) were checked in exact arithmetic mod p, the
  WHT orderings over the integers (±1 entries), and the §4.1 parameters by direct integer
  computation. The checks are kept as runnable scripts in `scripts/research/` (§9).

---

## 1. The paper in one page

### 1.1 Model

A *linear circuit* over a field `K` builds every gate as `a·u + b·v` from two available
values (inputs or earlier gates), with arbitrary `a, b ∈ K`. An output may select and scale a
single value, or return zero; outputs are free. `C_K(T)` is the minimum number of gates that
compute the matrix `T`. All logarithms are base 2.

### 1.2 Results

* **Theorem 1.1 (Fourier exponent).** Let `G_1..G_J` be finite abelian groups of common order
  `N ≥ 2`, with `N` invertible in `K` and `K` containing a primitive `exp(G_j)`-th root of
  unity. Let `T` be the direct sum of their Fourier transforms (forward or inverse per block).
  Then
  `c·J·N·√(log N) ≤ C_K(T) ≤ C_ε·J·N·(1 + log N)^{1/2+ε}`.
  Neither `c` nor `C_ε` is given numerically. The case `ε = 0` is left open.
* **Theorem 1.2 (robust lower bound).** The lower bound survives three relaxations, even all
  together and in the Zariski closure: feedback (a uniquely solvable system of `s` states), a
  low-rank correction (rank `≤ βh`), and a sparse correction
  (`|supp Z| ≤ η·h·2^{√(log N)/8}`). The conclusion is `s ≥ c·h·√log N` with `h = JN`.
* **Corollary 8.2 (formal convolution).** `J` independent products of polynomials of degree
  `< n` need `c·J·n·√log n` and admit `C_α·J·n·(1 + log n)^α` division-free gates, for every
  `α > 1/2`, uniformly in the field.
* **Batching does not help.** The `√log N` cost per sample remains even when gates mix
  different independent signals.

### 1.3 Proof architecture

| Part | Sections | Content | Constructive? |
|---|---|---|---|
| I | §2–3 | "Rectangle price" from spectral points of Strassen's asymptotic spectrum (companion paper [37]). The character table attains the maximal price `(L + √(L² + W²))·log N` (Thm 2.2), while a permutation costs `(L + W)·log N`; the gap is detectable at height `L ~ 1/√log N`. A projection lemma handles the batch, and the time expansion (Lemma 3.3) turns states into a rank budget. | **No.** It is a lower-bound proof with no algorithm. |
| II | §4–5 | Exact algorithm on prime tensor powers `D_ℓ^{⊗k}`. The transform is written as a product of `m` commuting queries. A low-degree predictor is exact on most rows (Hoeffding), and an exact spectral repair handles the rest. Pencil stages evaluate the predictor (Lemma 4.3), queries are shared through Hamming-distance Gram matrices (§5.2), and a recursion gives `O(ℓ^k (1 + k)^α)`. | Yes: finite, explicit, exact. |
| III | §6–8 | All lengths, over arbitrary fields. Synchronized shear words (Lemma 6.1), a geometric Newton factorization (Lemma 6.2), occupied workspace (6.3), register borrowing (6.4), division-free multiplication over any field (Thm 7.1), and geometric grids with Toeplitz factors (Thm 8.1). | Yes, but galactic. |

### 1.4 Relation to earlier bounds (as summarised in the paper's §1.2)

* Morgenstern [33]: at least `½·N log₂ N` additions if every scalar has modulus `≤ 1`. That
  bounded-coefficient restriction is exactly what the new lower bound removes, at the price of
  `√log N` instead of `log N`.
* Alman–Rao [4] lowered the leading constants (`23/24·N log₂ N` for Walsh–Hadamard over a field).
  [35] gave `o(N log N)` along a subsequence, and [34], [36] save a fixed positive power of
  `log N` at every length. The new result pins the exponent at exactly 1/2 from both sides.
* Rigidity: Valiant [48, 49], Alman–Williams [5], Dvir–Liu [22].

---

## 2. What is implementable and what is useful

| Paper component | Implementable? | Practical value | Where |
|---|---|---|---|
| Part I lower bound | No (non-constructive) | Context and optimality statement | This document only |
| §4 predict-and-repair (Lemmas 4.2–4.4, Thm 4.1) | Yes, exact, toy sizes | Research reference only | `oxifft-research` (Phase 1) |
| §5.1 query decomposition of `D_ℓ^{⊗Af}` | Yes | Research reference only | `oxifft-research` (Phase 1) |
| §5.2–5.4 sharing and recursion | Yes in principle (finite combinatorics) | Research only | `oxifft-research` (Phase 1b) |
| §5.5 / Prop 5.2 dyadic normalisation | Yes | Exact power-of-two scaling for the orthonormal WHT (even `k`) | `oxifft::wht` (Phase 0) |
| Lemma 6.2 geometric Newton factorisation | Yes | **Inverse CZT / geometric interpolation in `O(N log N)`** | `oxifft::chirp_z` (Phase 0) |
| Corollary 7.5 Toeplitz circuits | Yes, via FFT convolution | **Toeplitz mat-vec helpers** | `oxifft::conv`, `oxifft::ntt` (Phase 0) |
| Lemmas 6.1, 6.3, 6.4 (words, shears, workspace) | Yes, as circuit words | Research only | `oxifft-research` (Phase 2) |
| Thm 7.1 arbitrary-field convolution | Toy only | Possible spin-off: NTT over `F_{p²}` (evaluate first) | Phase 2 |
| Lemma 7.3 Rader-type binomial coordinates | Yes | Research only; related to the existing Rader solver | Phase 2 |

---

## 3. Why this does not make OxiFFT faster (quantitative)

### 3.1 Stage count: a necessary condition

Theorem 4.1 replaces `m` sequential query stages with `(ℓ + 2)·b` pencil stages, where (§4.1):

```
r      = least integer with 2^r ≥ 2m
μ      = m(ℓ−1)/2
B      = (ℓ−1)·⌈√(2mr)⌉
u, v   = ⌊μ − B⌋, ⌈μ + B⌉
D_pred = v − u                      (degree of the predictor)
b      = least power of ℓ that is ≥ max(2, D_pred)
```

Exact values for `ℓ = 2`, computed on 2026-11-27. `scripts/research/sqrtlog_proto.py` asserts
every entry, and TODO `rs-params` will reproduce them in Rust as `bin/sqrtlog_params`:

| m | r | B | [u, v] | D_pred | b | (ℓ+2)·b | (ℓ+2)·b / m |
|---:|---:|---:|---|---:|---:|---:|---:|
| 60 | 7 | 29 | [1, 59] | 58 | 64 | 256 | 4.27 |
| 100 | 8 | 40 | [10, 90] | 80 | 128 | 512 | 5.12 |
| 1,000 | 11 | 149 | [351, 649] | 298 | 512 | 2,048 | 2.05 |
| 2,000 | 12 | 220 | [780, 1220] | 440 | 512 | 2,048 | 1.02 |
| 4,000 | 13 | 323 | [1677, 2323] | 646 | 1,024 | 4,096 | 1.02 |
| 5,000 | 14 | 375 | [2125, 2875] | 750 | 1,024 | 4,096 | 0.82 |
| 10,000 | 15 | 548 | [4452, 5548] | 1,096 | 2,048 | 8,192 | 0.82 |
| 100,000 | 18 | 1,898 | [48102, 51898] | 3,796 | 4,096 | 16,384 | 0.16 |
| 1,000,000 | 21 | 6,481 | [493519, 506481] | 12,962 | 16,384 | 65,536 | 0.07 |

* `ℓ = 2`: `(ℓ+2)·b < m` holds first at **m = 2049** and for **every m ≥ 4097** (checked up
  to 10⁶).
* `ℓ = 3`: first at **m = 32806**, and for every **m ≥ 98416** (also checked up to 10⁶).
* The paper's window is non-trivial (it excludes some count value) only from **m = 60**
  (`ℓ = 2`). Below that, the predictor is `F` itself and no repair happens.

### 3.2 What the stage count hides (each item only makes things worse)

1. **Array size.** §5.1 uses `A = 2(m + D_aux − 1) ≥ 2m` axes, with `f ≥ 1` digits each.
   Here `D_aux` is the dimension of §5.2's auxiliary space, *not* `D_pred`. One recursion level
   therefore needs `N ≥ ℓ^{2m}`, which is `≥ 2^{4098}` at `m = 2049`. Counting the inactive
   digits that supply the batch, it is roughly `ℓ^{3m}` near break-even (an estimate, not a
   proven bound).
2. **Batch width.** As the construction is written, every shift `β ∈ (Z/ℓ)^m` is used equally
   often. Lemma 4.3 then gives each shift a block of `b^h` rows, where `h` is the number of
   monomials of `P_β` (up to `Σ_{i≤D_pred} C(m,i)·(ℓ−1)^i`). So `W ≥ ℓ^m · b^h`.
3. **Cost per stage.** A pencil stage costs about
   `C_{ℓ,L}·D_aux·((1 + log q)^L + m·q^{−(L−t)})` axis calls per row (eq. 5.2), with
   `C_{ℓ,L}` unspecified. The factor `(1 + log q)^L` is absorbed by `m^η` only for
   astronomically large `m`.
4. **Cost model.** Theorem 5.1 counts indexing and address arithmetic as unit cost and
   ignores memory traffic, cache behaviour and SIMD width, which are exactly what dominate
   OxiFFT's wall-clock time.
5. **Floating point.** The predictor is a high-degree polynomial whose exactness relies on
   cancellation. Prop 5.2 bounds the error of the normalised binary template by `C·u·(1+k)^B`,
   with `B` unspecified.

**Conclusion.** Production stays `O(N log N)`: Cooley–Tukey, Stockham, split-radix and
codelets. If the theorem is correct, classical FFTs are within a `√log N·(log N)^ε` factor of
optimal in gate count, which is a statement about optimality, not a speed-up opportunity.

---

## 4. Baseline: what OxiFFT has today (checked against the tree on 2026-11-27)

| Need | Status | Location |
|---|---|---|
| Walsh–Hadamard transform | **Absent**. Reachable only indirectly, as a complex `PlanND` with dims `[2; k]`. | — |
| ℓ-ary tensor transform `D_ℓ^{⊗k}` | Complex: `PlanND` with dims `[ℓ; k]`. Exact mod p: **absent**. | `oxifft/src/api/plan/types_nd.rs` |
| Inverse CZT / geometric interpolation | **Absent**. Only the forward CZT exists (Bluestein / Rabiner–Schafer–Rader). | `oxifft/src/chirp_z/` |
| Toeplitz mat-vec / triangular solve | **Absent**. Only `convolve`, `correlate`, `polynomial_multiply`. | `oxifft/src/conv/mod.rs` |
| Exact mod-p arithmetic | `mod_mul` (u128 intermediate), `mod_pow`, `mod_inv`, `is_prime`, `primitive_root` are public. `NttPlan` takes power-of-two sizes with `p ≡ 1 (mod n)`. | `oxifft/src/ntt/` |
| Quad precision | `F128` (software binary128) implements `kernel::Float` (feature `f128-support`). | `oxifft/src/kernel/{f128_type,float}.rs` |
| Batched transforms | `VrankGeq1Solver` (howmany / stride / dist) | `oxifft/src/dft/solvers/vrank_geq1.rs` |
| SIMD abstraction | `simd::traits::SimdVector`: `splat`, load/store, `add`, `sub`, `mul`, `div`, FMA. **No lane shuffles.** | `oxifft/src/simd/traits.rs` |
| Threading | `ParallelConfig` thresholds, rayon pool | `oxifft/src/threading/` |
| Op counting | Codegen `Expr` / `Program::op_count` (symbolic codelets) | `oxifft-codegen-impl/src/symbolic.rs` |
| Good's PFA, Rader, Bluestein | Present (PFA for 15/21/35) | `dft/codelets/winograd_pfa.rs`, `dft/solvers/` |
| Linear-circuit IR in the paper's gate model | **Absent** | — |

---

## 5. Architecture decisions

* **D1: practical by-products go into `oxifft`.** That means a new `wht` module, an ICZT in
  `chirp_z`, Toeplitz helpers in `conv`, and exact variants in `ntt`. No new dependencies.
  Everything is `no_std + alloc` capable; threading code sits behind the `threading` feature.
* **D2: research code goes into a new workspace crate, `oxifft-research`** (`publish = false`),
  following the `oxifft-bench` precedent.
  * It depends on `oxifft` (NTT arithmetic, WHT) and carries `#![forbid(unsafe_code)]`.
  * It is listed in both `members` and `default-members` (pure Rust, no system deps), so its
    tests run in the standard gates.
  * Every test must therefore finish in seconds. Heavy experiments are `#[ignore]` or binaries.
  * *Rejected alternative:* a `research` feature inside `oxifft`. That would widen the
    published crate's API and semver surface, and every `--all-features` gate would compile it.
* **D3: exact arithmetic first.** Research algorithms are validated over `F_p`, where "correct"
  means bit-identical to a direct reference.
  * Justification: the identities of Theorem 4.1 live over `R_ℓ = Z[1/ℓ, ζ]` and specialise to
    any commutative `R_ℓ`-algebra. `F_p` with `ℓ | p − 1` and a chosen primitive ℓ-th root is
    such an algebra. In a field, any distinct Vandermonde nodes have unit differences.
  * Primes: 998244353 (`p − 1 = 2²³·7·17`) serves `ℓ ∈ {2, 7, 17}`. Goldilocks
    `2⁶⁴ − 2³² + 1` (`p − 1 = 2³²·3·5·17·257·65537`) serves `ℓ ∈ {2, 3, 5, 17, 257, 65537}`.
  * Lemma 4.3 also needs `b | p − 1` with `b = ℓ^a`. Goldilocks gives `b ≤ 3` for `ℓ = 3`, so
    the toolkit includes a prime search.
  * Floating point appears only in explicit stability experiments.
* **D4: gate model = the paper's.** A gate is a binary linear `a·u + b·v`; selecting, scaling
  or zeroing an output is free. The IR also reports conventional counts (additions, scalar
  multiplications, `±1`-coefficient gates), so its numbers can be related to FLOPs and to
  Morgenstern-style bounded-coefficient counts.
* **D5: COOLJAPAN policy.**
  * Pure Rust; no `unwrap()` / `expect()` outside tests; typed `#[non_exhaustive]` error enums.
  * No new raw intrinsics. SIMD goes only through `SimdVector`, `unsafe` stays confined to its
    load/store calls with `SAFETY:` comments (as in the existing kernels), and a safe scalar
    reference path always exists.
  * Files stay under 2000 lines (`rslines 50`); workspace dependencies; zero warnings;
    `cargo deny check bans` clean.
* **D6: no performance or optimality marketing.** README and CHANGELOG describe the Phase 0
  features on their own merits. Rustdoc and design docs may cite the paper as "preprint,
  unverified".
* **D7: Patent-Free.** The Phase 0 items are classical. Before any paper-derived algorithm
  leaves `oxifft-research`, confirm its IP status.

---

## 6. Phase 0: practical by-products in `oxifft`

### 6.1 `oxifft::wht`: Walsh–Hadamard transform

**Math.** `N = 2^k`, `(H_N x)[ν] = Σ_x (−1)^{popcount(x & ν)}·x[x]`, `H_N = D_2^{⊗k}`, `H_N² = N·I`.

**Orderings** (formulas verified for `N ≤ 32`):

* *Natural (Hadamard):* row index `ν`.
* *Sequency (Walsh):* sequency index `s` maps to natural row `bitrev_k(gray(s))`, where
  `gray(s) = s ⊕ (s >> 1)`. That row has exactly `s` sign changes.
* *Dyadic (Paley):* index `p` maps to natural row `bitrev_k(p)`. Paley row `p` is the product of
  the Rademacher functions `R_{i+1}` over the set bits `i` of `p`, where `R_1` is the MSB
  square wave.

Implement the orderings as an output permutation cached in the plan; an in-place Gray-code
butterfly network is a later optimisation.

**Scaling.**

* `None`: plain `±1`.
* `Orthonormal`: `2^{−k/2}`. For even `k` this factor is an exact power of two, so the scaling
  adds no rounding (cf. Prop 5.2). Odd `k` needs one extra `1/√2`.
* `ByN`: `1/N`, the inverse of `None`.

**Algorithm.**

* In place, `k` radix-2 stages of `(u, v) → (u + v, u − v)`. That is `N·log₂ N` add/sub
  operations, which equals the paper's gate count for this circuit.
* The stages commute (they are tensor factors on distinct bits), so the stage order is free:
  * fuse 2–3 stages per memory pass (radix-4/8);
  * cache-block by running all low-bit stages inside L1/L2-sized contiguous blocks, then the
    high-bit stages across blocks (or a recursive, cache-oblivious variant);
  * with `threading`, parallelise the low-bit stages over contiguous blocks and the high-bit
    stages over strided columns, using the existing `ParallelConfig` thresholds.

**SIMD.** `SimdVector` has no lane shuffles. Stages on bits `≥ log₂(LANES)` are vertical vector
add/sub. The low `log₂(LANES)` stages run either as a scalar in-cache pre-pass, or, for
batches, in a *batch-interleaved* layout where every stage is vertical.

**Floating-point contract.** Different stage orders round differently. Optimised paths must
agree with the scalar reference within `(k + 1)·ε·Σ|x_i|` per output, and are bit-exact only
when the stage order is identical. Integer and mod-p paths are always bit-exact.

**Types.** `f32`, `f64`, and generic `T: Float` (including `F16`/`F128` via the scalar path);
`Complex<T>` (componentwise); `u64` mod p (`wht_mod`).

**Applications.** Dyadic (XOR) convolution:
`(a ⊛ b)[k] = Σ_{i⊕j=k} a_i·b_j = N^{−1}·H(Ha ⊙ Hb)`, in a float and an exact mod-p variant.

**ℓ-ary (Chrestenson).** Over `C` no new API is needed: document `PlanND` with dims `[ℓ; k]`.
The exact `F_p` version belongs to `oxifft-research` (§7.4).

**Indicative API** (names may change during implementation):

```rust
pub enum WhtOrder { Natural, Sequency, Dyadic }
pub enum WhtScale { None, Orthonormal, ByN }
#[non_exhaustive]
pub enum WhtError { NotPowerOfTwo(usize), LengthMismatch { expected: usize, got: usize }, InvalidModulus(u64) }

pub struct WhtPlan<T: Float> { /* n, order, scale, permutation table, parallel config */ }
impl<T: Float> WhtPlan<T> {
    pub fn new(n: usize, order: WhtOrder, scale: WhtScale) -> Result<Self, WhtError>;
    pub fn execute(&self, data: &mut [T]) -> Result<(), WhtError>;
    pub fn execute_complex(&self, data: &mut [Complex<T>]) -> Result<(), WhtError>;
    pub fn execute_batch(&self, data: &mut [T], howmany: usize, dist: usize) -> Result<(), WhtError>;
}
pub fn fwht<T: Float>(data: &mut [T]) -> Result<(), WhtError>;            // natural, unscaled
pub fn wht_mod(data: &mut [u64], modulus: u64) -> Result<(), WhtError>;   // exact
pub fn xor_convolve<T: Float>(a: &[T], b: &[T]) -> Result<Vec<T>, WhtError>;
pub fn xor_convolve_mod(a: &[u64], b: &[u64], modulus: u64) -> Result<Vec<u64>, WhtError>;
```

### 6.2 Inverse CZT and geometric interpolation (Lemma 6.2)

The square CZT (`M = N`) is `X = V_N(W)·diag(A^{−n})·x`, where `V_N(q) = (q^{ij})_{0≤i,j<N}`.
It is invertible iff the nodes are distinct, i.e. `W^k ≠ 1` for `1 ≤ k < N`.

**Factorisation.** Every formula below was verified mod p for `N = 1..16`, for generic `q` and
for `q` a primitive `N`-th root:

```
H_0 = 1,  H_i = Π_{k=1..i} (1 − q^k)
L_ij = (−1)^j q^{C(j,2)} H_i / H_{i−j}  (i ≥ j),  0 otherwise
L    = D_H · T · D_s,   D_H = diag(H_i),  T_ij = 1/H_{i−j} (lower-triangular Toeplitz),
                        D_s = diag((−1)^j q^{C(j,2)})
V    = L · Δ^{−1} · Lᵀ,  Δ = diag(L_ii) = diag((−1)^i q^{C(i,2)} H_i)
T^{−1} is explicit (Euler's q-exponential identity): lower-triangular Toeplitz with
        t'_k = (−1)^k q^{C(k,2)} / H_k      — no power-series inversion needed
V^{−1} = D_H^{−1} · (T^{−1})ᵀ · diag((−1)^i q^{−C(i,2)} H_i) · T^{−1} · D_H^{−1}
```

**Execute order.**

1. Scale by `1/H_i`.
2. Apply the lower Toeplitz `t'` (a causal, truncated convolution).
3. Scale by `(−1)^i q^{−C(i,2)} H_i`.
4. Apply the upper Toeplitz `t'` (reverse, convolve, reverse).
5. Scale by `1/H_i`, then by `A^n`.

Only one kernel (`t'`) is involved, and its FFT is precomputed in the plan. Each execute costs
4 FFTs of length `≥ 2N − 1`.

**Conditioning (inherent).**

* When `|q| ≠ 1`, the chirps `q^{±C(i,2)}` under- or overflow super-exponentially.
* `|H_k|` becomes tiny when `q^k ≈ 1`, for example on narrow zoom bands. The Vandermonde matrix
  is genuinely ill-conditioned there; this is not an implementation defect.

Mitigations:

* typed errors for these cases;
* an exact mod-p variant;
* an `F128` path (to be tested: `IcztPlan<F128>` is not yet verified to compile);
* a documented domain of validity.

**Prior art.** An `O(N log N)` ICZT has been published before (Sukhoy & Stoytchev, 2019).
For Newton and Vandermonde factorisations see the paper's refs [12, §5], [30], [39]; for
circuits, [34], [35].

**Indicative API.**

* `IcztPlan<T: Float>::new(n, a, w) -> CztResult<Self>` and
  `execute(&self, input, output) -> CztResult<()>`.
* `CztError` is `#[non_exhaustive]`, so the new variants (`NonSquare`, `NodesNotDistinct { k }`,
  `NonFinite`) are additive.
* Exact variants: `ntt::geometric_evaluate(coeffs, q, p)` and
  `ntt::geometric_interpolate(values, q, p)`, built on `ntt_convolve`.

### 6.3 Toeplitz helpers (Corollary 7.5's practical counterpart)

* `conv::toeplitz_matvec(first_col, first_row, x)`: a general `m×n` Toeplitz matrix times a
  vector, using one linear convolution. Real and complex. Returns an error if
  `first_col[0] != first_row[0]`.
* `conv::lower_toeplitz_matvec` and `conv::upper_toeplitz_matvec`: causal and anti-causal
  truncated convolutions (used by the ICZT).
* `ntt::toeplitz_matvec_mod`: the exact variant.
* *Optional:* `conv::lower_toeplitz_solve(first_col, b)`, a power-series inverse by Newton
  iteration in `O(n log n)`, for kernels without an explicit inverse.

### 6.4 Documentation

Add `examples/wht.rs` and `examples/iczt.rs`, README feature entries, and a CHANGELOG
*Unreleased* entry. Following D6, the README does not mention the paper.

---

## 7. Phase 1: exact reference implementation of Part II (`oxifft-research`)

### 7.1 Crate layout

```
oxifft-research/                 publish = false, #![forbid(unsafe_code)]
  Cargo.toml                     deps: oxifft.workspace; dev: proptest.workspace
  src/lib.rs
  src/field.rs                   F_p helpers: roots of unity of order r | p−1, prime search, small dense solve
  src/circuit/                   linear-circuit IR (§7.3)
  src/chrestenson.rs             exact S = D_ℓ^{⊗k} over F_p (§7.4)
  src/queries.rs                 QuerySystem trait, TranslationQueries, QuadraticQueries (§7.5)
  src/predictor.rs               Lemma 4.2 (§7.6)
  src/pencil.rs                  Lemma 4.3 (§7.7)
  src/repair.rs                  Lemma 4.4 (§7.8)
  src/theorem41.rs               end-to-end program + counters (§7.9)
  src/params.rs                  §4.1 / §5 parameter calculator (§7.10)
  src/bin/sqrtlog_params.rs      prints the §3 tables
  tests/golden.rs                the single golden test target: `mod expected` holds the §9
                                 constants, and each component item appends its tests here
```

### 7.2 Exact field toolkit

* `F_p` helpers over `u64`, built on `oxifft::ntt::{mod_mul, mod_pow, mod_inv, is_prime, primitive_root}`.
* `root_of_unity(order, p)` returns `g^{(p−1)/order}` for a primitive root `g`, and an error if
  `order ∤ p − 1`.
* `find_prime(divisor, min_bits)` returns the smallest prime `p ≡ 1 (mod divisor)` above
  `2^{min_bits}`.
* Small dense Gaussian elimination mod p, for the repair tables.

### 7.3 Linear-circuit IR (`circuit`)

* **Data.**
  * `Wire = Input(usize) | Gate(usize)`
  * `Gate { a: E, u: Wire, b: E, v: Wire }`
  * `Output = Zero | Scaled { c: E, w: Wire }`
  * `LinearCircuit<E> { n_in, gates, outputs }`
* **Counts.**
  * `gates()`: the paper's `C_K`.
  * `depth()`.
  * `pm1_gates()`: gates with `a, b ∈ {±1}`, i.e. pure add/sub.
  * `general_gates()`.
  * Conventional `(adds, muls)`.
* **Operations.**
  * `eval` over mod p, `f64` and `Complex<f64>`.
  * `dense_matrix` for small `n`.
  * `verify_random(trials)` uses random vectors mod p. A wrong linear map survives one trial
    with probability at most `1/p`.
  * `transpose` applies Tellegen's principle; the resulting gate count is reported, not assumed.
  * `compose`.
  * `direct_sum` builds `J` independent blocks (Theorem 1.1's batched setting).
  * `tensor` builds `A ⊗ B` by the row–column method.
* **Builders.**
  * Radix-2 DIT DFT over `F_p` and over `C`: exactly `N·log₂ N` gates, since each butterfly is
    two gates.
  * WHT: `N·log₂ N` gates, all `±1`.
  * Radix-ℓ tensor transform.
* *Optional bridge:* convert an `oxifft-codegen-impl::symbolic::Program` into a
  `LinearCircuit<f64>` whenever every `Mul` has a constant operand. This reports paper-model
  counts for the existing codelets.

### 7.4 Exact Chrestenson transform `S = D_ℓ^{⊗k}`

The forward transform is `x̂(ν) = Σ_x ζ^{⟨x,ν⟩}·x(x)` over `(Z/ℓ)^k`. The inverse uses `ζ^{−1}`
and the factor `ℓ^{−k}`. For `ℓ = 2`, delegate to `oxifft::wht::wht_mod`.

### 7.5 Query systems

The `QuerySystem` trait provides:

* `n()`, `k()`, `m()`;
* `exponents(ν)`, returning `k_j(ν) ∈ Z/ℓ`;
* `apply_power(j, a, row)`, which applies `Q_j^a` in ordinary coordinates;
* `apply_f(row)`, the ground truth `F`.

Two implementations:

* **`TranslationQueries { v_j ∈ (Z/ℓ)^k }`.**
  * `Q_j = τ_{v_j}` with `(τ_v x)(x) = x(x − v)`.
  * In the `S`-basis the multiplier is `ζ^{⟨v,ν⟩}`, and `F = τ_{Σ v_j}`.
  * Cheap, with a trivial ground truth.
* **`QuadraticQueries { m, d, f }` (§5.1).**
  * The address is two halves of `d` axes with `f` digit columns each.
  * `k_j(X,Z) = Σ_c ( X_{c,j} Z_{c,j} + Σ_{i>m} X_{c,i} Z_{c,i} )`. This needs `m ≡ 1 (mod ℓ)`
    whenever auxiliary axes exist (`d > m`).
  * Ground truth (paper p. 20): per digit pair, the kernel `(x, y) → (s, t′)` is
    `ℓ^{−1}·ζ^{(x−s)(t′−y)}`. So `F = ℓ^{−df}·Φ_out·Π_swap·D_ℓ^{⊗Af}·Φ_in`: diagonal phases and
    an exchange of the two halves.
  * The toy implementation applies `Q_j^a` through `S`. The explicit-kernel check must iterate
    over non-zero inputs only (`O(n·nnz)`); a dense `O(n²)` loop is far too slow at `n = 3^{10}`.

### 7.6 Lemma 4.2: the integral-interpolation predictor

* **Shifts.** Row `i` carries a shift `β(i) ∈ (Z/ℓ)^m`, and every shift is used equally often.
* **Count.** `c(ν, β) = Σ_j ((k_j(ν) + β_j) mod ℓ)`, computed as an ordinary integer.
* **Exceptional rows.** The *number* of bad shifts `{β : c ∉ [u, v]}` is the same at every
  frequency, because `β ↦ k + β` is a bijection. Only *which* rows are bad depends on `ν`. The
  exceptional set `J(ν)` is the set of rows whose shift is bad, and `s = max_ν |J(ν)|`.
* **Window.** Either the paper's parameters (§3.1) or an explicit `[u, v]`. The explicit form is
  required for toy `m`: the paper's window is trivial below `m = 60` (`ℓ = 2`), and the batch
  `W ≥ ℓ^m` must stay small.
* **Construction.**

  ```
  I_{j,b}   = ℓ^{−1} Σ_{a=0}^{ℓ−1} ζ^{a(β_j − b)} Q_j^a                      (indicator of b_j = b)
  g_{j,h'}  = Σ_b C(b, h') I_{j,b}   (h' ≥ 1),   constant 1 for h' = 0
  f_j(T)    = 1 + Σ_{h'=1}^{ℓ−1} g_{j,h'} T^{h'}
  L_h       = [T^h] (1+T)^{−u} Π_j f_j(T)            ([T^h](1+T)^{−u} = C(−u, h), an integer)
  P_β       = ζ^{u − Σ_j β_j} Σ_{h=0}^{D_pred} (ζ − 1)^h L_h
  ```

* **Backends.**
  1. `multiplier(k)`: scalar evaluation at `q_j = ζ^{k_j}`.
  2. *Direct*: a truncated operator product in ordinary coordinates, costing
     `m·(D_pred + 1)·(ℓ − 1)` query applications per row. **It is correct but not
     cost-faithful**, so its counts must never be reported as the paper's cost.
  3. *Monomial expansion*: keys are `(a_1..a_m)` with `a_j ∈ 0..ℓ−1` and at most `D_pred`
     non-zero entries. It feeds Lemma 4.3.
* **Property.** `P_β(k) = ζ^{Σ k_j}` whenever `c ∈ [u, v]`. Test it exhaustively for small `m`
  and by sampling otherwise.

### 7.7 Lemma 4.3: pencil evaluation

* `b` is the least power of `ℓ` that is `≥ max(2, D_pred)`, and `ξ` is a primitive `b`-th root
  of unity (this needs `b | p − 1`).
* Pad each monomial to `b` affine-linear factors `λ_{i,0..b−1}`. Define
  `S_i e_r = λ_{ir} e_{r+1 mod b}` and `Z e_r = ξ^r e_r`, and set
  `L = Σ_{i=1}^{h} Z^{⊗(i−1)} ⊗ S_i ⊗ I^{⊗(h−i)}` on blocks of `b^h` rows.
* Then `L^b = p·I`, by Potter's identity: the mixed Gaussian binomials vanish at a primitive
  `b`-th root.
* **Counting convention.** One pencil stage is one application of `L` to *all* blocks of the
  batch. A per-block counter overcounts by the number of shifts.
* This is feasible only for tiny `h`, because each block has `b^h` rows.

### 7.8 Lemma 4.4: full-rate Hermite repair

Inputs: the batch `X` (`W` rows); the predictor `P` with known multipliers `p_i(ν)`; the sets
`J(ν)`; and `z(ν)` with `z^ℓ = 1`.

1. Build the Vandermonde matrix `H` (`s × W`) whose rows are the powers `0..s−1` of distinct nodes.
2. Compute `PX`, then `HPX` and `HX` (`2s` rows). Forward-convert those `2s` rows.
3. At each `ν`: `He = H·(PX)^ − z·H·X̂`, and `e_J = (first |J| rows of H_J)^{−1}·He[..|J|]`.
4. Let `g(y) = y − ℓ^{−1}·y·(y^ℓ − 1)`, so that `g(z) = z` and `g′(z) = 0`. Then
   `D_z(y) = (g(y) − z)/(y − z)²` is an exact polynomial division.
5. Choose `a` with `H_Jᵀ·a = (D_z(p_i)·e_i)_{i∈J}`, using the right inverse with `a` supported
   on the first `|J|` coordinates. The table returns `(a, z·a)`.
6. Inverse-convert those `2s` rows. Then `Z = Hᵀ·(rows of a)` and `FZ = Hᵀ·(rows of z·a)`.
7. Output `g(P)X − PZ + FZ`. Computing `g(P)X` reuses `PX` and needs `P^{ℓ+1}X`, which takes
   `ℓ` more applications; one more application gives `PZ`.

The error on row `i` is `(p_i − z)·(D_z(p_i)·e_i − Ẑ_i)`. The second factor vanishes on `J` and
the first vanishes off `J`, so the whole batch is exact.

**Counts:** exactly `ℓ + 2` predictor applications, `4s` full-row conversions, and one spectral
table on `2s` rows.

### 7.9 Theorem 4.1 end-to-end, and counters

Counters to report:

* predictor applications;
* batch-level pencil stages, which equal `(ℓ+2)·b` with the pencil backend;
* query applications;
* full-row conversions;
* spectral-table width;
* circuit-IR gate counts, wherever the pieces are emitted as circuits.

### 7.10 Parameter calculator

`params.rs` and `bin/sqrtlog_params` reproduce the §3 tables:

* `r`, `B`, `u`, `v`, `D_pred`, `b`, `(ℓ+2)·b`, and the break-even `m` values;
* the first non-trivial window;
* the Hoeffding check `2·exp(−2B²/(m(ℓ−1)²)) ≤ 1/(2m³)`;
* the lower bounds on `A` and on `log_ℓ N`.

Constants that the paper leaves unspecified (`c`, `C_ε`, `C_{ℓ,L}`, Prop 5.2's `B`) are
reported as unspecified, never guessed.

---

## 8. Phase 1b (stretch), Phase 2 (speculative) and Part I

### 8.1 Phase 1b: §5.2–§5.4 sharing and recursion (toy, exact)

* **Labels.** `𝒱 = {0..q−1}^L` and `Γ(v, w) = 1 − Δ(v, w)^{ℓ−1}` over `F_ℓ`, where `Δ` is the
  Hamming distance. The rank is `D_aux = O_{ℓ,L}(q^{ℓ−1})`. Quotienting by the radical gives
  vectors `d_v` with `⟨d_v, d_w⟩ = Γ(v, w)`.
* **Identity decomposition.** Use `p(k) = Π_{h=1}^{t}(1 − k/(ℓh))` with `t = ⌊L/ℓ⌋` to split
  the identity into charged and free rectangles. Verify at `q = 2` and small `L` that the
  rectangles sum to the identity and that the operator identity (5.1) holds.
* **Endpoint transforms (§5.3).** Toy sizes only. Add the accounting of (5.2)/(5.3) to the
  parameter calculator.
* **Prop 5.2 stability experiment.** Compare the normalised binary template in `f64` against
  `F128`, and measure how the error grows with `k`. This is purely empirical, since `B` is
  unspecified.

### 8.2 Phase 2: fields beyond `F_p` and Part III toys (start only after Phase 1 exits)

* **Fields.** A `FieldElem` trait with an `F_p` implementation, and extension fields
  `F_{p^e} = F_p[X]/(f)`. Reduce by the monic modulus using the reversed-quotient trick of
  Lemma 7.2 (`V^rev ≡ D^rev·Q^rev mod Y^e`).
* **Candidate spin-off: NTT over `F_{p²}`.** The group order `p² − 1` supplies power-of-two
  roots when `p − 1` does not. For example, with `p = 2⁶¹ − 1`, `p² − 1 = 2⁶²·(2⁶⁰ − 1)`.
  Upstream into `oxifft::ntt` only if benchmarks justify it.
* **Toys.**
  * Lemma 7.3: `E[x]/(x^p − 1) ≅ E × E[Y]/(Y^{p−1} − λ)` via Rader-ordered Lagrange resolvents.
    For `p = 3` this gives `E[Y]/(Y² + 3)`.
  * Lemma 7.4: one deformation parameter shared by all axes.
  * Lemmas 6.1, 6.3 and 6.4 as circuit words in the IR.
  * Theorem 8.1: geometric grids, reusing the Phase 0 ICZT.

### 8.3 Part I

Documentation only (§1 of this file). Revisit if the lower-bound constant `c` is ever made
explicit.

---

## 9. Golden tests (verified 2026-11-27)

Two standard-library Python scripts in `scripts/research/` assert every value below:
`sqrtlog_proto.py` covers T1–T6 and T9 (and the §3.1 table), and `lemma62_wht_check.py` covers
T7 and T8. T1–T7 use exact arithmetic mod p; T8 and T9 use integer arithmetic. Re-run both after
any change to this section or to §3.1 (see `scripts/research/README.md`). The Rust port must
match them bit for bit. In the table, `p = 998244353` unless stated otherwise, "exact" means the
output equals `F·X` on every row, and `wt(β) = Σ_j β_j` is the weight of a shift.

| ID | Setting | Expected |
|---|---|---|
| **T1** | The paper's example (p. 16): `ℓ = 2`, `m = 3`, `Q_j` = translation by `e_j` on `(Z/2)³` (`n = 8`), window `[1, 2]` | `P_000 = −(Q₁ + Q₂ + Q₃)`; in general `P_β = (−1)^{wt(β)}(2c − 3) = −(−1)^{wt(β)}·Σ_j (−1)^{β_j} Q_j`. At exponent `k` the bad shifts are `{k, k̄}`. **Pencil backend:** `b = 2`, `h = 3`, 8 rows per shift, `W = 64`, `s = 16`, **(ℓ+2)·b = 8 batch-level pencil stages**, 4 predictor applications, `4s = 64` row conversions. **Direct backend:** `W = 8`, `s = 2`, 8 conversions. Exact in both cases. |
| **T2** | `ℓ = 2`, `m = 6`, random `v_j ∈ (Z/2)⁴` (`n = 16`), window `[2, 4]` | `W = 64`; `s = 14` (bad counts `{0, 1, 5, 6}`: 1 + 6 + 6 + 1); 4 predictor applications; 56 conversions; exact. |
| **T3** | `ℓ = 3`, `p = 2⁶⁴ − 2³² + 1`, `m = 4`, `v_j ∈ (Z/3)²` (`n = 9`), window `[2, 6]` | `W = 81`; `s = 10`; `ℓ + 2 = 5` predictor applications; 40 conversions; exact. |
| **T4** | §5.1 quadratic queries, `ℓ = 2`, `m = 3`, `f = 1`, `d ∈ {3, 4}` (`d = 4` adds one auxiliary axis), window `[1, 2]` | `Π_j Q_j` equals the explicit kernel `ℓ^{−1} ζ^{(x−s)(t′−y)}` per digit pair (`n = 64, 256`). Theorem 4.1 toy: `W = 8`, `s = 2`, exact. |
| **T5** | §5.1 with `ℓ = 3`, `m = 4 ≡ 1 (mod 3)`, `d = 5` (one auxiliary axis), Goldilocks | Kernel identity exact (sparse input, `n = 3¹⁰`). |
| **T6** | Lemma 4.3 alone: `(ℓ = 2, b = 4, h = 4)` and `(ℓ = 3, b = 3, h = 4)`, random monomials, random evaluation points | `L^b·v = p(point)·v` exactly. |
| **T7** | Lemma 6.2: `N = 1..16` with generic `q`, and `q` = a primitive `N`-th root for every `N ≤ 16` dividing `p − 1` (1, 2, 4, 7, 8, 14, 16) | `V = LΔ^{−1}Lᵀ`; `L = D_H·T·D_s`; `T·T^{−1} = I` with the explicit `t'_k`; the compact `V^{−1}` of §6.2 satisfies `V·V^{−1} = I`; ICZT round trip exact. |
| **T8** | WHT orderings, `N = 2..32` | The sequency row `bitrev(gray(s))` has `s` sign changes; the Paley row `bitrev(p)` is the Rademacher product. |
| **T9** | §4.1 parameters | `ℓ = 2`: first non-trivial window at `m = 60` (`r = 7`, `B = 29`, `[1, 59]`, `D_pred = 58`); `(ℓ+2)·b < m` first at `m = 2049` and for all `m ≥ 4097`. `ℓ = 3`: 32806 and 98416. Break-even scanned up to `m = 10⁶`; every §3.1 table entry matches. |

For every toy run the number of predictor applications must equal `ℓ + 2`, and the number of
row conversions must equal `4s`.

---

## 10. Verification gates (every phase)

* `cargo fmt --all`
* `cargo clippy --workspace --all-targets --all-features -- -D warnings`
* `cargo nextest run --workspace --all-features`
* `cargo test --doc --all-features`
* `cargo doc --all-features` with no warnings
* `cargo deny check bans`
* For new `oxifft` modules: `cargo check -p oxifft --no-default-features`, also with
  `--target thumbv7em-none-eabihf`. Any new feature gates are added to
  `scripts/feature_matrix_sweep.sh`.
* `rslines 50`: no file reaches 2000 lines.
* No `unwrap()` / `expect()` outside `#[cfg(test)]`.

---

## 11. Risks and open questions

| Risk | Mitigation |
|---|---|
| The paper is unrefereed, and possibly wrong | Phase 0 does not depend on its correctness. Phase 1 checks only finite identities (exactness), not the asymptotic claims. |
| Toy sizes explode (`W ≥ ℓ^m·b^h`) | Explicit windows; tiny `h` for Lemma 4.3; the direct backend elsewhere; tests that run in seconds. |
| ICZT conditioning | Exact mod-p variant, `F128` path, documented domain, typed errors. |
| SIMD WHT without shuffles | Scalar low-bit pre-pass or batch-interleaved layout; tolerance-based float tests. |
| Scope creep into Phase 2 | Phase 2 starts only after Phase 1's exit criteria are met, and is marked speculative. |
| IP | Patent-Free check (D7) before paper-derived code leaves `oxifft-research`. |

Open questions (none of these are answered in the paper):

* **Derandomised shift families.** Can far fewer than `ℓ^m` shifts keep the bad fraction
  `≤ 1/(2m³)` for *every* exponent vector?
* **Cheaper structured evaluation.** Is there something between Lemma 4.3's `b^h`-row blocks
  and the `m·D_pred`-stage direct product that exploits the product form `Π_j f_j(T)`?
* **Explicit constants.** What are explicit values for `c` and `C_ε`?

---

## 12. References

The numbers below are the paper's own reference numbers; bibliographic details are in the
paper.

* [4] Alman–Rao
* [5] Alman–Williams
* [8] complex-model saving greater than 0.0039
* [11] Bluestein
* [12] Newton change of basis (§5)
* [19] Cooley–Tukey
* [22] Dvir–Liu
* [24] Good
* [27] Hoeffding
* [30], [39] Vandermonde factorisations
* [33] Morgenstern
* [34]–[36] sub-`N log N` constructions
* [37] the companion planar-price paper
* [38] tape multiplication
* [41] Potter
* [43] Rader
* [46] Strassen's asymptotic spectrum
* [48, 49] Valiant

External prior art: a published `O(N log N)` inverse CZT (Sukhoy & Stoytchev, 2019).
