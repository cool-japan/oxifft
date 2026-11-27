#!/usr/bin/env python3
"""Exact (mod p) reference for Part II of "The logarithmic exponent of finite Fourier transforms"
(preprint 2026-11-24). It backs golden tests T1-T6 and T9 and the §3.1 parameter table of
docs/design_logarithmic_exponent.md.

Checked at toy sizes, in exact arithmetic over F_p (p = 998244353 or the Goldilocks prime):
  * Lemma 4.2  integral-interpolation predictor P_beta (general ell);
  * Lemma 4.3  matrix (pencil) evaluation, L^b = p * I;
  * Lemma 4.4  full-rate Hermite repair, which gives exactly F on the whole batch (Theorem 4.1);
  * Sec. 5.1   the product of quadratic queries equals the Fourier transform up to phases and a
               half-swap (the explicit per-digit-pair kernel).
Checked by integer arithmetic:
  * Sec. 4.1   the parameter formulas: the design §3.1 table, the first non-trivial window and
               the break-even m values.
Every number that design §3.1 and §9 cite for these tests is asserted; see the EXPECTED_*
constants below.

Python >= 3.8, standard library only. Run from the repository root:

    python3 -I -B scripts/research/sqrtlog_proto.py

A final "ALL CHECKS PASSED" line and exit status 0 mean every check held; a failed check exits
with status 1. The checks do not use `assert`, so they still run under `python3 -O`.
"""
import itertools
import random
import sys
from math import comb, isqrt

GOLDILOCKS = (1 << 64) - (1 << 32) + 1
P998 = 998244353

# ---------------------------------------------------------------- golden values (design §3.1, §9)
# Theorem 4.1 toy runs: input length n, batch width W, spectral-table width s, pencil parameters
# b and h, and the counters of design §7.9. Keys match the labels used in main().
EXPECTED_RUNS = {
    "T1 pencil": {
        "W": 64,
        "s": 16,
        "b": 2,
        "h": 3,
        "predictor_applications": 4,
        "batch_pencil_stages": 8,
        "row_conversions": 64,
    },
    "T1 direct": {"W": 8, "s": 2, "predictor_applications": 4, "row_conversions": 8},
    "T2": {"W": 64, "s": 14, "predictor_applications": 4, "row_conversions": 56},
    "T3": {"W": 81, "s": 10, "predictor_applications": 5, "row_conversions": 40},
    "T4 d=3": {"n": 64, "W": 8, "s": 2},
    "T4 d=4": {"n": 256, "W": 8, "s": 2},
}
EXPECTED_T5_N = 3**10
# Design §3.1 table, ell = 2: (m, r, B, u, v, D_pred, b, (ell+2)*b, (ell+2)*b/m to two decimals).
EXPECTED_TABLE_ELL2 = [
    (60, 7, 29, 1, 59, 58, 64, 256, "4.27"),
    (100, 8, 40, 10, 90, 80, 128, 512, "5.12"),
    (1_000, 11, 149, 351, 649, 298, 512, 2_048, "2.05"),
    (2_000, 12, 220, 780, 1_220, 440, 512, 2_048, "1.02"),
    (4_000, 13, 323, 1_677, 2_323, 646, 1_024, 4_096, "1.02"),
    (5_000, 14, 375, 2_125, 2_875, 750, 1_024, 4_096, "0.82"),
    (10_000, 15, 548, 4_452, 5_548, 1_096, 2_048, 8_192, "0.82"),
    (100_000, 18, 1_898, 48_102, 51_898, 3_796, 4_096, 16_384, "0.16"),
    (1_000_000, 21, 6_481, 493_519, 506_481, 12_962, 16_384, 65_536, "0.07"),
]
# T9: first m whose paper window excludes some count value (ell = 2): (m, r, B, u, v, D_pred).
EXPECTED_FIRST_NONTRIVIAL_ELL2 = (60, 7, 29, 1, 59, 58)
# T9: per ell, (first m with (ell+2)*b < m, last m <= BREAK_EVEN_SCAN_LIMIT where it fails).
EXPECTED_BREAK_EVEN = {2: (2049, 4096), 3: (32806, 98415)}
BREAK_EVEN_SCAN_LIMIT = 10**6


class CheckFailed(Exception):
    """A reference identity or golden value did not hold."""


def require(cond, *context):
    """Always-on check: unlike `assert`, it is not stripped by `python3 -O`."""
    if not cond:
        raise CheckFailed(" ".join(str(c) for c in context))


class Field:
    def __init__(self, p, ell):
        self.p = p
        self.ell = ell
        require((p - 1) % ell == 0, "ell does not divide p - 1:", ell, p)
        a = 2
        while True:
            z = pow(a, (p - 1) // ell, p)
            if z != 1:
                break
            a += 1
        self.zeta = z  # primitive ell-th root (ell prime)

    def inv(self, a):
        a %= self.p
        require(a != 0, "inverse of zero")
        return pow(a, self.p - 2, self.p)

    def root_of_unity(self, order):
        require((self.p - 1) % order == 0, "no root of unity of order", order, "mod", self.p)
        for a in range(2, 1000):
            w = pow(a, (self.p - 1) // order, self.p)
            if all(pow(w, order // q, self.p) != 1 for q in prime_factors(order)):
                return w
        raise ValueError("no root")


def prime_factors(n):
    out, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            out.add(d)
            n //= d
        d += 1
    if n > 1:
        out.add(n)
    return out


# ---------------------------------------------------------------- rows / transforms
def digits(idx, ell, k):
    return [(idx // ell**i) % ell for i in range(k)]


def undigits(ds, ell):
    return sum(d * ell**i for i, d in enumerate(ds))


def transform(F, row, k, inverse=False):
    """S = D_ell^{(x)k}:  xhat(nu) = sum_x zeta^{<x,nu>} x(x)   (inverse: zeta^-1, scale ell^-k)."""
    p, ell = F.p, F.ell
    z = F.inv(F.zeta) if inverse else F.zeta
    x = list(row)
    n = ell**k
    stride = 1
    for _ in range(k):
        for base in range(n):
            if (base // stride) % ell != 0:
                continue
            vals = [x[base + t * stride] for t in range(ell)]
            for f in range(ell):
                x[base + f * stride] = sum(vals[t] * pow(z, t * f, p) for t in range(ell)) % p
        stride *= ell
    if inverse:
        s = F.inv(pow(ell, k, p))
        x = [v * s % p for v in x]
    return x


def translate(F, row, v, k):
    """(tau_v x)(x) = x(x - v): multiplier zeta^{<v,nu>} in the S-basis."""
    ell = F.ell
    out = [0] * len(row)
    for idx in range(len(row)):
        d = digits(idx, ell, k)
        src = undigits([(d[i] - v[i]) % ell for i in range(k)], ell)
        out[idx] = row[src]
    return out


# ---------------------------------------------------------------- query systems
class TranslationQueries:
    """Q_j = tau_{v_j};  k_j(nu) = <v_j, nu> mod ell;  F = tau_{sum v_j}."""

    def __init__(self, F, k, vecs):
        self.F, self.k, self.vecs, self.m = F, k, vecs, len(vecs)
        self.n = F.ell**k

    def apply_power(self, j, a, row):
        v = [(a * c) % self.F.ell for c in self.vecs[j]]
        return translate(self.F, row, v, self.k)

    def exponents(self, nu):
        d = digits(nu, self.F.ell, self.k)
        return [sum(a * b for a, b in zip(v, d)) % self.F.ell for v in self.vecs]

    def apply_F(self, row):
        tot = [sum(v[i] for v in self.vecs) % self.F.ell for i in range(self.k)]
        return translate(self.F, row, tot, self.k)


class QuadraticQueries:
    """Sec. 5.1 with f = 1: address (x_1..x_d, y_1..y_d); m distinguished axes, d-m auxiliary.
    Q_j multiplier zeta^{X_j Z_j + sum_{i>m} X_i Z_i}; prod_j Q_j = S^-1 diag(zeta^{<X,Z>}) S
    when m = 1 (mod ell)."""

    def __init__(self, F, m, d):
        require(d == m or m % F.ell == 1, "auxiliary axes need m = 1 (mod ell):", m, d)
        self.F, self.m, self.d, self.k = F, m, d, 2 * d
        self.n = F.ell ** (2 * d)

    def exponents(self, nu):
        ds = digits(nu, self.F.ell, 2 * self.d)
        X, Z = ds[: self.d], ds[self.d :]
        aux = sum(X[i] * Z[i] for i in range(self.m, self.d))
        return [(X[j] * Z[j] + aux) % self.F.ell for j in range(self.m)]

    def apply_power(self, j, a, row):  # via S (generic, toy sizes only)
        p = self.F.p
        xh = transform(self.F, row, self.k)
        for nu in range(self.n):
            xh[nu] = xh[nu] * pow(self.F.zeta, a * self.exponents(nu)[j], p) % p
        return transform(self.F, xh, self.k, inverse=True)

    def apply_F(self, row):
        p = self.F.p
        xh = transform(self.F, row, self.k)
        for nu in range(self.n):
            xh[nu] = xh[nu] * pow(self.F.zeta, sum(self.exponents(nu)), p) % p
        return transform(self.F, xh, self.k, inverse=True)

    def explicit_kernel_apply(self, row):
        """Paper p.20: per digit pair, kernel (x,y)->(s,t') = ell^-1 zeta^{(x-s)(t'-y)}.
        Iterates over the non-zero inputs only, O(n * nnz)."""
        F, ell, d, p = self.F, self.F.ell, self.d, self.F.p
        out = [0] * self.n
        sc = F.inv(pow(ell, d, p))
        nz = [(row[i_], digits(i_, ell, 2 * d)) for i_ in range(self.n) if row[i_] != 0]
        zp = [pow(F.zeta, e, p) for e in range(ell)]
        for o in range(self.n):
            od = digits(o, ell, 2 * d)
            s, t = od[:d], od[d:]
            acc = 0
            for val, idg in nz:
                x, y = idg[:d], idg[d:]
                e = sum((x[i] - s[i]) * (t[i] - y[i]) for i in range(d))
                acc += val * zp[e % ell]
            out[o] = acc * sc % p
        return out


# ---------------------------------------------------------------- windows and Sec. 4.1 parameters
def shift_count(kvec, beta, ell):
    """c = sum_j ((k_j + beta_j) mod ell): the count that the window [u, v] tests."""
    return sum((kj + bj) % ell for kj, bj in zip(kvec, beta))


def bad_rows(kvec, row_shift, u, v, ell):
    """Exceptional set J(nu): the rows whose count leaves the window [u, v]."""
    return [i for i, beta in enumerate(row_shift) if not u <= shift_count(kvec, beta, ell) <= v]


def ceil_sqrt(x):
    s = isqrt(x)
    return s if s * s == x else s + 1


def least_power_at_least(base, x):
    b = 1
    while b < x:
        b *= base
    return b


def paper_params(m, ell):
    """Sec. 4.1 parameters (design §3.1): (r, B, u, v, D_pred, b, (ell+2)*b) for m queries."""
    r = (2 * m - 1).bit_length()  # least integer r with 2^r >= 2m
    B = (ell - 1) * ceil_sqrt(2 * m * r)
    mu2 = m * (ell - 1)  # 2*mu
    u = (mu2 - 2 * B) // 2  # floor(mu - B)
    v = -((-(mu2 + 2 * B)) // 2)  # ceil(mu + B)
    b = least_power_at_least(ell, max(2, v - u))
    return r, B, u, v, v - u, b, (ell + 2) * b


# ---------------------------------------------------------------- Lemma 4.2 predictor
def gen_binom(top, h):
    """C(top, h) for any integer top (top may be negative)."""
    num = 1
    for i in range(h):
        num *= top - i
    den = 1
    for i in range(1, h + 1):
        den *= i
    require(num % den == 0, "generalised binomial is not an integer:", top, h)
    return num // den


class Predictor:
    """P_beta = zeta^{u - sum beta} sum_{h<=D} (zeta-1)^h L_h,
    L_h = [T^h] (1+T)^{-u} prod_j f_j(T),  f_j(T) = 1 + sum_{h'>=1} g_{j,h'} T^{h'},
    g_{j,h'} = sum_b C(b,h') I_{j,b},  I_{j,b} = ell^-1 sum_a zeta^{a(beta_j - b)} Q_j^a."""

    def __init__(self, F, beta, u, v):
        self.F, self.beta, self.u, self.v, self.D = F, beta, u, v, v - u
        p, ell, z = F.p, F.ell, F.zeta
        il = F.inv(ell)
        # c[j][h'][a] : coefficient of Q_j^a in g_{j,h'}
        self.c = []
        for bj in beta:
            rows = [[0] * ell for _ in range(ell)]
            rows[0][0] = 1  # constant coefficient "1"
            for hp in range(1, ell):
                for a in range(ell):
                    s = sum(comb(b, hp) * pow(z, (a * (bj - b)) % ell, p) for b in range(ell))
                    rows[hp][a] = s * il % p
            self.c.append(rows)
        self.pre = [gen_binom(-u, h) % p for h in range(self.D + 1)]
        self.post = [pow(z - 1, h, p) for h in range(self.D + 1)]
        self.scale = pow(z, (u - sum(beta)) % ell, p)

    # ---- scalar multiplier at exponent vector kvec (q_j = zeta^{k_j})
    def multiplier(self, kvec):
        F, p, ell = self.F, self.F.p, self.F.ell
        Y = list(self.pre)
        for j, kj in enumerate(kvec):
            g = [sum(self.c[j][hp][a] * pow(F.zeta, a * kj % ell, p) for a in range(ell)) % p for hp in range(ell)]
            newY = [0] * (self.D + 1)
            for h in range(self.D + 1):
                acc = 0
                for hp in range(0, min(h, ell - 1) + 1):
                    acc += g[hp] * Y[h - hp]
                newY[h] = acc % p
            Y = newY
        return self.scale * sum(self.post[h] * Y[h] for h in range(self.D + 1)) % p

    # ---- operator application in ordinary coordinates (direct backend)
    def apply(self, Q, row, counter):
        F, p, ell = self.F, self.F.p, self.F.ell
        Y = [[x * self.pre[h] % p for x in row] for h in range(self.D + 1)]
        for j in range(Q.m):
            # precompute Q_j^a Y_h for a = 1..ell-1
            powers = [[None] + [Q.apply_power(j, a, Y[h]) for a in range(1, ell)] for h in range(self.D + 1)]
            counter["query_applications"] += (ell - 1) * (self.D + 1)
            newY = []
            for h in range(self.D + 1):
                acc = [0] * len(row)
                for hp in range(0, min(h, ell - 1) + 1):
                    for a in range(ell):
                        cf = self.c[j][hp][a]
                        if cf == 0:
                            continue
                        src = Y[h - hp] if a == 0 else powers[h - hp][a]
                        for i in range(len(row)):
                            acc[i] += cf * src[i]
                newY.append([x % p for x in acc])
            Y = newY
        out = [0] * len(row)
        for h in range(self.D + 1):
            for i in range(len(row)):
                out[i] += self.post[h] * Y[h][i]
        return [x * self.scale % p for x in out]

    # ---- explicit monomial expansion: key = tuple(a_1..a_m), a_j in 0..ell-1
    def monomials(self):
        p, ell = self.F.p, self.F.ell
        m = len(self.beta)
        Y = [dict() for _ in range(self.D + 1)]
        for h in range(self.D + 1):
            if self.pre[h]:
                Y[h][(0,) * m] = self.pre[h]
        for j in range(m):
            newY = [dict() for _ in range(self.D + 1)]
            for h in range(self.D + 1):
                for hp in range(0, min(h, ell - 1) + 1):
                    for mono, cf in Y[h - hp].items():
                        for a in range(ell):
                            g = self.c[j][hp][a]
                            if g == 0:
                                continue
                            require(mono[j] == 0, "query", j, "already used in monomial", mono)
                            key = mono[:j] + (a,) + mono[j + 1 :]
                            newY[h][key] = (newY[h].get(key, 0) + cf * g) % p
            Y = newY
        total = {}
        for h in range(self.D + 1):
            for mono, cf in Y[h].items():
                total[mono] = (total.get(mono, 0) + cf * self.post[h]) % p
        return {k: v * self.scale % p for k, v in total.items() if v * self.scale % p}


# ---------------------------------------------------------------- Lemma 4.3 pencil
class Pencil:
    """L = sum_i Z^{(x)(i-1)} (x) S_i (x) I,  S_i e_r = lambda_{ir} e_{r+1 mod b},  Z e_r = xi^r e_r.
    L^b = p * I on a block of b^h rows.  lambda's are operator monomial factors."""

    def __init__(self, F, monos, b, xi):
        self.F, self.b, self.xi = F, b, xi
        self.h = len(monos)
        self.factors = []  # per monomial: list of b factors, each (coef, j, a) or (coef, None, 0)
        for mono, cf in monos:
            fs = [(j, a) for j, a in enumerate(mono) if a != 0]
            require(len(fs) <= b, "monomial has more than b factors:", mono, b)
            lst = [(cf, fs[0][0], fs[0][1])] if fs else [(cf, None, 0)]
            lst += [(1, j, a) for j, a in fs[1:]]
            while len(lst) < b:
                lst.append((1, None, 0))
            self.factors.append(lst)

    def stage(self, Q, block, counter):
        """One pencil stage on one shift's block: block is dict tuple(r_1..r_h) -> row."""
        p, b, h = self.F.p, self.b, self.h
        n = len(next(iter(block.values())))
        out = {key: [0] * n for key in block}
        for key in block:
            for i in range(h):
                prev = list(key)
                prev[i] = (key[i] - 1) % b
                cf, j, a = self.factors[i][prev[i]]
                src = block[tuple(prev)]
                if j is not None:
                    src = Q.apply_power(j, a, src)
                    counter["query_applications"] += 1
                ph = pow(self.xi, sum(key[:i]) % b, p) * cf % p
                acc = out[key]
                for t in range(n):
                    acc[t] += ph * src[t]
        counter["block_pencil_stages"] += 1
        return {kk: [x % p for x in vv] for kk, vv in out.items()}


# ---------------------------------------------------------------- Lemma 4.4 repair
def poly_divide_by_square(F, gcoef, z):
    """(g(y) - z) / (y - z)^2 over F_p; gcoef ascending coefficients of g. Returns quotient coeffs."""
    p = F.p
    num = list(gcoef)
    num[0] = (num[0] - z) % p
    for _ in range(2):  # divide twice by (y - z) via synthetic division
        deg = len(num) - 1
        q = [0] * deg
        carry = 0
        for i in range(deg, 0, -1):
            carry = (num[i] + carry * z) % p if i != deg else num[i]
            q[i - 1] = carry
        rem = (num[0] + q[0] * z) % p
        require(rem == 0, "g(y) - z not divisible by (y - z)^2")
        num = q
    return num


def eval_poly(F, coef, y):
    acc = 0
    for c in reversed(coef):
        acc = (acc * y + c) % F.p
    return acc


def solve(F, A, rhs):
    """Gaussian elimination mod p (square, invertible)."""
    p, n = F.p, len(A)
    M = [list(A[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] % p)
        M[col], M[piv] = M[piv], M[col]
        iv = F.inv(M[col][col])
        M[col] = [x * iv % p for x in M[col]]
        for r in range(n):
            if r != col and M[r][col]:
                f = M[r][col]
                M[r] = [(x - f * y) % p for x, y in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


# ---------------------------------------------------------------- Theorem 4.1 end to end
def run_theorem_4_1(F, Q, u, v, rows_per_shift=1, backend="direct", label=""):
    """Every shift beta in (Z/ell)^m gets rows_per_shift rows of a random batch X. The predictor
    (Lemma 4.2, applied directly or through Lemma 4.3 pencils) plus the Hermite repair (Lemma 4.4)
    must reproduce F X exactly. Returns n, W, s, b, h and the counters of design §7.9."""
    p, ell, m = F.p, F.ell, Q.m
    shifts = list(itertools.product(range(ell), repeat=m))
    preds = {beta: Predictor(F, list(beta), u, v) for beta in shifts}
    row_shift = [beta for beta in shifts for _ in range(rows_per_shift)]
    W = len(row_shift)
    n = Q.n
    X = [[random.randrange(p) for _ in range(n)] for _ in range(W)]
    counter = {
        "predictor_applications": 0,
        "query_applications": 0,
        "block_pencil_stages": 0,
        "batch_pencil_stages": 0,
        "row_conversions": 0,
    }

    kvecs = [Q.exponents(nu) for nu in range(n)]
    s = max(len(bad_rows(kv, row_shift, u, v, ell)) for kv in kvecs)

    # ---- Lemma 4.2 scalar check on every (shift, frequency) whose count lies in the window
    for beta, P in preds.items():
        for kv in kvecs:
            if u <= shift_count(kv, beta, ell) <= v:
                zmul = pow(F.zeta, sum(kv) % ell, p)
                require(P.multiplier(kv) == zmul, "Lemma 4.2 failed: beta =", beta, "k =", kv)

    # ---- predictor application on the whole batch
    b = h = None
    if backend == "pencil":
        b = least_power_at_least(ell, max(2, v - u))
        xi = F.root_of_unity(b)
        pencils = {beta: Pencil(F, sorted(P.monomials().items()), b, xi) for beta, P in preds.items()}
        h = max(pc.h for pc in pencils.values())
        require(
            all(rows_per_shift == b**pc.h for pc in pencils.values()),
            "pencil blocks need b^h rows per shift:",
            rows_per_shift,
            b,
            h,
        )
        rows_of = {beta: [i for i in range(W) if row_shift[i] == beta] for beta in shifts}
        keys_of = {beta: list(itertools.product(range(b), repeat=pencils[beta].h)) for beta in shifts}

    def apply_P(rows):
        counter["predictor_applications"] += 1
        if backend == "direct":
            return [preds[row_shift[i]].apply(Q, rows[i], counter) for i in range(W)]
        blocks = {beta: {key: rows[i] for key, i in zip(keys_of[beta], rows_of[beta])} for beta in shifts}
        for _ in range(b):  # one batch-level stage: every shift's block advances once, in lockstep
            for beta in shifts:
                blocks[beta] = pencils[beta].stage(Q, blocks[beta], counter)
            counter["batch_pencil_stages"] += 1
        out = [None] * W
        for beta in shifts:
            for key, i in zip(keys_of[beta], rows_of[beta]):
                out[i] = blocks[beta][key]
        return out

    # ---- Lemma 4.4
    nodes = [i + 1 for i in range(W)]
    H = [[pow(x, r, p) for x in nodes] for r in range(s)]

    def matrows(M, rows):  # (len(M) x W) . (W x n)
        return [[sum(M[a][i] * rows[i][t] for i in range(len(rows))) % p for t in range(n)] for a in range(len(M))]

    PX = apply_P(X)
    HPX = matrows(H, PX)
    HX = matrows(H, X)
    spec_HPX = [transform(F, r, Q.k) for r in HPX]
    spec_HX = [transform(F, r, Q.k) for r in HX]
    counter["row_conversions"] += 2 * s
    il = F.inv(ell)
    g = [0] * (ell + 2)
    g[1] = (1 + il) % p  # y - ell^-1 y (y^ell - 1) = (1 + 1/ell) y - (1/ell) y^{ell+1}
    g[ell + 1] = (-il) % p
    A_spec = [[0] * n for _ in range(s)]
    ZA_spec = [[0] * n for _ in range(s)]
    for nu in range(n):
        kv = kvecs[nu]
        zmul = pow(F.zeta, sum(kv) % ell, p)
        J = bad_rows(kv, row_shift, u, v, ell)
        if not J:
            continue
        j = len(J)
        He = [(spec_HPX[r][nu] - zmul * spec_HX[r][nu]) % p for r in range(s)]
        HJ = [[H[r][i] for i in J] for r in range(j)]  # first j rows: square Vandermonde
        eJ = solve(F, HJ, He[:j])
        Dz = poly_divide_by_square(F, g, zmul)
        target = [eval_poly(F, Dz, preds[row_shift[i]].multiplier(kv)) * eJ[t] % p for t, i in enumerate(J)]
        HJt = [[H[r][i] for r in range(j)] for i in J]
        a = solve(F, HJt, target) + [0] * (s - j)
        for r in range(s):
            A_spec[r][nu] = a[r]
            ZA_spec[r][nu] = zmul * a[r] % p
    A_ord = [transform(F, r, Q.k, inverse=True) for r in A_spec]
    ZA_ord = [transform(F, r, Q.k, inverse=True) for r in ZA_spec]
    counter["row_conversions"] += 2 * s
    Ht = [[H[r][i] for r in range(s)] for i in range(W)]
    Zrows = matrows(Ht, A_ord)
    FZ = matrows(Ht, ZA_ord)
    powers = [PX]
    for _ in range(ell):
        powers.append(apply_P(powers[-1]))  # P^2 X .. P^{ell+1} X
    gPX = [[(g[1] * powers[0][i][t] + g[ell + 1] * powers[ell][i][t]) % p for t in range(n)] for i in range(W)]
    PZ = apply_P(Zrows)
    out = [[(gPX[i][t] - PZ[i][t] + FZ[i][t]) % p for t in range(n)] for i in range(W)]
    expect = [Q.apply_F(X[i]) for i in range(W)]
    exact = out == expect
    pencil_info = f" b={b} h={h}" if backend == "pencil" else ""
    print(
        f"[{label}] ell={ell} m={m} window=[{u},{v}] D_pred={v - u} n={n} W={W} s={s} "
        f"backend={backend}{pencil_info} -> exact={exact} {counter}"
    )
    require(exact, label, ": the repaired output differs from F X")
    require(counter["predictor_applications"] == ell + 2, label, ": predictor applications != ell + 2")
    require(counter["row_conversions"] == 4 * s, label, ": row conversions != 4s")
    if backend == "pencil":
        require(counter["batch_pencil_stages"] == (ell + 2) * b, label, ": batch-level pencil stages != (ell+2) b")
    return {"n": n, "W": W, "s": s, "b": b, "h": h, **counter}


def expect_run(label, result):
    """Compare a Theorem 4.1 run with its row of design §9."""
    for key, want in EXPECTED_RUNS[label].items():
        require(result[key] == want, label, ":", key, "=", result[key], "but design §9 expects", want)


# ---------------------------------------------------------------- T1 closed forms
def check_t1_predictors(F, u, v):
    """Design §9 T1 (ell = 2, m = 3, window [1, 2]): P_000 = -(Q1 + Q2 + Q3) and, for every beta,
    P_beta = (-1)^wt(beta) (2c - 3) = -(-1)^wt(beta) sum_j (-1)^beta_j Q_j;
    at exponent k the bad shifts are {k, complement of k}."""
    p, m = F.p, 3
    shifts = list(itertools.product(range(2), repeat=m))
    for beta in shifts:
        sgn = 1 if sum(beta) % 2 == 0 else -1  # (-1)^wt(beta)
        P = Predictor(F, list(beta), u, v)
        monos = P.monomials()
        if beta == (0, 0, 0):
            print("[T1] P_000 monomials (key = query powers):", monos)
        want = {}
        for j in range(m):
            key = tuple(1 if i == j else 0 for i in range(m))
            want[key] = (-sgn * (1 if beta[j] == 0 else -1)) % p
        require(monos == want, "T1: monomials of P_beta, beta =", beta, monos)
        for k in shifts:
            c = shift_count(k, beta, 2)
            require(P.multiplier(list(k)) == (sgn * (2 * c - 3)) % p, "T1: P_beta multiplier, beta =", beta, "k =", k)
    for k in shifts:
        bad = {shifts[i] for i in bad_rows(k, shifts, u, v, 2)}
        complement = tuple(1 - x for x in k)
        require(bad == {k, complement}, "T1: bad shifts at k =", k, bad)
    print("[T1] P_beta = (-1)^wt(beta) (2c - 3) = -(-1)^wt(beta) sum_j (-1)^beta_j Q_j for all 8 beta; bad shifts {k, k-bar}")


# ---------------------------------------------------------------- Lemma 4.3 standalone
def check_lemma_4_3(F, b, h, nvars, trials=3):
    p = F.p
    xi = F.root_of_unity(b)
    for _ in range(trials):
        pt = [random.randrange(p) for _ in range(nvars)]
        monos = []
        for _ in range(h):
            deg = random.randint(0, b)
            vs = [random.randrange(nvars) for _ in range(deg)]
            monos.append((random.randrange(1, p), vs))
        pval = sum(cf * eval_vars(vs, pt, p) for cf, vs in monos) % p
        dim = b**h
        keys = list(itertools.product(range(b), repeat=h))
        index = {k: i for i, k in enumerate(keys)}
        lam = []
        for cf, vs in monos:
            f = [eval_vars(vs[:1], pt, p) * cf % p] + [pt[x] for x in vs[1:]]
            while len(f) < b:
                f.append(1)
            lam.append(f)
        vec = [random.randrange(p) for _ in range(dim)]
        cur = vec
        for _ in range(b):
            nxt = [0] * dim
            for key in keys:
                acc = 0
                for i in range(h):
                    prev = list(key)
                    prev[i] = (key[i] - 1) % b
                    acc += pow(xi, sum(key[:i]) % b, p) * lam[i][prev[i]] * cur[index[tuple(prev)]]
                nxt[index[key]] = acc % p
            cur = nxt
        require(cur == [x * pval % p for x in vec], "T6: L^b != p * I, b =", b, "h =", h)
    print(f"[T6 Lemma 4.3] ell={F.ell} b={b} h={h}: L^b = p*I verified ({trials} random points)")


def eval_vars(vs, pt, p):
    acc = 1
    for x in vs:
        acc = acc * pt[x] % p
    return acc


# ---------------------------------------------------------------- T9 and the §3.1 table
def check_parameters():
    """Design §3.1 table and golden T9, by integer arithmetic."""
    for row in EXPECTED_TABLE_ELL2:
        m = row[0]
        got = paper_params(m, 2)
        ratio = f"{got[6] / m:.2f}"
        require(got + (ratio,) == row[1:], "§3.1 table, m =", m, ": computed", got, ratio, "expected", row[1:])
    print(f"[T9 Sec 4.1] ell=2: all {len(EXPECTED_TABLE_ELL2)} rows of the design §3.1 table match")
    m = 1
    while True:
        r, B, u, v, D, _, _ = paper_params(m, 2)
        if u >= 1 or v <= m - 1:  # the window excludes some count value in [0, m]
            break
        m += 1
    found = (m, r, B, u, v, D)
    require(found == EXPECTED_FIRST_NONTRIVIAL_ELL2, "T9: first non-trivial window", found)
    print(f"[T9 Sec 4.1] ell=2: first non-trivial paper window at m={m}: r={r} B={B} [u,v]=[{u},{v}] D_pred={D}")
    for ell, want in EXPECTED_BREAK_EVEN.items():
        first = last_fail = None
        for m in range(1, BREAK_EVEN_SCAN_LIMIT + 1):
            if paper_params(m, ell)[6] < m:
                if first is None:
                    first = m
            else:
                last_fail = m
        require((first, last_fail) == want, "T9: break-even for ell =", ell, ":", (first, last_fail), "expected", want)
        print(
            f"[T9 Sec 4.1] ell={ell}: (ell+2)*b < m first at m={first}; last failure at m={last_fail}, "
            f"so it holds for every m in [{last_fail + 1}, {BREAK_EVEN_SCAN_LIMIT}]"
        )


def main():
    random.seed(20261127)
    # T1: the paper's illustrative example (p. 16), m = 3 binary queries, window 1 <= c <= 2
    F2 = Field(P998, 2)
    QA = TranslationQueries(F2, 3, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    check_t1_predictors(F2, 1, 2)
    expect_run("T1 pencil", run_theorem_4_1(F2, QA, 1, 2, rows_per_shift=8, backend="pencil", label="T1 pencil"))
    expect_run("T1 direct", run_theorem_4_1(F2, QA, 1, 2, rows_per_shift=1, backend="direct", label="T1 direct"))
    # T2: larger custom window, random translation vectors
    vecs = [[random.randrange(2) for _ in range(4)] for _ in range(6)]
    expect_run("T2", run_theorem_4_1(F2, TranslationQueries(F2, 4, vecs), 2, 4, label="T2"))
    # T3: ell = 3 over Goldilocks
    F3 = Field(GOLDILOCKS, 3)
    vecs3 = [[random.randrange(3) for _ in range(2)] for _ in range(4)]
    expect_run("T3", run_theorem_4_1(F3, TranslationQueries(F3, 2, vecs3), 2, 6, label="T3"))
    # T4: Sec. 5.1 quadratic queries; F = Fourier transform up to phases / half exchange
    for m, d in [(3, 3), (3, 4)]:
        QQ = QuadraticQueries(F2, m, d)
        row = [random.randrange(P998) for _ in range(QQ.n)]
        require(QQ.apply_F(row) == QQ.explicit_kernel_apply(row), "T4: kernel identity failed, m =", m, "d =", d)
        print(f"[T4 Sec 5.1] m={m} d={d} n={QQ.n}: prod_j Q_j == ell^-d * phases * D^(x)2d * half-swap (exact)")
        expect_run(f"T4 d={d}", run_theorem_4_1(F2, QQ, 1, 2, label=f"T4 d={d}"))
    # T5: ell = 3, m = 4 = 1 (mod 3), one auxiliary axis
    QQ3 = QuadraticQueries(F3, 4, 5)
    require(QQ3.n == EXPECTED_T5_N, "T5: n =", QQ3.n, "but design §9 expects", EXPECTED_T5_N)
    row = [0] * QQ3.n  # sparse input keeps the O(n * nnz) explicit kernel cheap
    for _ in range(3):
        row[random.randrange(QQ3.n)] = random.randrange(1, GOLDILOCKS)
    require(QQ3.apply_F(row) == QQ3.explicit_kernel_apply(row), "T5: kernel identity failed")
    print(f"[T5 Sec 5.1] ell=3 m=4 d=5 n={QQ3.n} (aux axis, m = 1 mod ell): kernel identity exact")
    # T6: Lemma 4.3 alone
    check_lemma_4_3(F2, 4, 4, 5)
    check_lemma_4_3(F3, 3, 4, 5)
    # T9 and the §3.1 table
    check_parameters()
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckFailed as err:
        print(f"CHECK FAILED: {err}", file=sys.stderr)
        sys.exit(1)
