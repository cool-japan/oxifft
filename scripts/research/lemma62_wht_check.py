#!/usr/bin/env python3
"""Exact reference checks for golden tests T7 and T8 of docs/design_logarithmic_exponent.md.

T7 (design §6.2, paper Lemma 6.2), exact arithmetic mod p = 998244353, N = 1..16:
  * V_ij = q^{ij} factors as V = L Delta^-1 L^T, where H_i = prod_{k=1..i} (1 - q^k),
    L_ij = (-1)^j q^{C(j,2)} H_i / H_{i-j} for i >= j, and Delta = diag(L_ii);
  * L = D_H T D_s, with T_ij = 1 / H_{i-j} for i >= j and D_s = diag((-1)^j q^{C(j,2)});
  * T^-1 is lower-triangular Toeplitz with t'_k = (-1)^k q^{C(k,2)} / H_k (Euler's identity);
  * V^-1 = L^-T Delta L^-1, and the ICZT round trip x = diag(A^n) V^-1 X is exact;
  * the compact form V^-1 = D_H^-1 (T^-1)^T diag((-1)^i q^{-C(i,2)} H_i) T^-1 D_H^-1.
  Nodes: a random generic q for every N, and q = a primitive N-th root of unity for every
  N <= 16 that divides p - 1 (the DFT case).
T8 (design §6.1), integer arithmetic, N = 2..32:
  * the sequency-s row of the Walsh-Hadamard matrix is natural row bitrev(gray(s)) and has
    exactly s sign changes;
  * the Paley-p row is natural row bitrev(p) and equals the product of Rademacher functions.

Python >= 3.8, standard library only. Run from the repository root:

    python3 -I -B scripts/research/lemma62_wht_check.py

A final "ALL CHECKS PASSED" line and exit status 0 mean every check held; a failed check exits
with status 1. The checks do not use `assert`, so they still run under `python3 -O`.
"""
import random
import sys
from math import comb

P = 998244353  # p - 1 = 2^23 * 7 * 17; 3 is a primitive root


class CheckFailed(Exception):
    """A reference identity did not hold."""


def require(cond, *context):
    """Always-on check: unlike `assert`, it is not stripped by `python3 -O`."""
    if not cond:
        raise CheckFailed(" ".join(str(c) for c in context))


def inv(a):
    return pow(a % P, P - 2, P)


def sign(j):
    """(-1)^j mod P."""
    return 1 if j % 2 == 0 else P - 1


def matmul(A, B):
    return [[sum(A[i][t] * B[t][j] for t in range(len(B))) % P for j in range(len(B[0]))] for i in range(len(A))]


def eye(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def transpose(A):
    return [list(r) for r in zip(*A)]


def diag(v):
    return [[v[i] if i == j else 0 for j in range(len(v))] for i in range(len(v))]


def h_products(N, q):
    """H_i = prod_{k=1..i} (1 - q^k) for i = 0..N-1 (H_0 = 1)."""
    H = [1]
    for i in range(1, N):
        H.append(H[-1] * (1 - pow(q, i, P)) % P)
    return H


def explicit_t_inverse(N, q, H):
    """T^-1: lower-triangular Toeplitz with t'_k = (-1)^k q^{C(k,2)} / H_k (Euler's identity)."""
    return [
        [sign(i - j) * pow(q, comb(i - j, 2), P) * inv(H[i - j]) % P if i >= j else 0 for j in range(N)]
        for i in range(N)
    ]


# ---------------------------------------------------------------- T7: Lemma 6.2 and the ICZT
def check_lemma_6_2(N, q):
    require(all(pow(q, k, P) != 1 for k in range(1, N)), "T7: nodes not distinct, N =", N, "q =", q)
    V = [[pow(q, i * j, P) for j in range(N)] for i in range(N)]
    H = h_products(N, q)
    L = [
        [sign(j) * pow(q, comb(j, 2), P) * H[i] * inv(H[i - j]) % P if i >= j else 0 for j in range(N)]
        for i in range(N)
    ]
    Dl = [L[i][i] for i in range(N)]
    require(V == matmul(matmul(L, diag([inv(d) for d in Dl])), transpose(L)), "T7: V != L Delta^-1 L^T, N =", N)
    Tm = [[inv(H[i - j]) if i >= j else 0 for j in range(N)] for i in range(N)]
    DH, Ds = diag(H), diag([sign(j) * pow(q, comb(j, 2), P) % P for j in range(N)])
    require(L == matmul(matmul(DH, Tm), Ds), "T7: L != D_H T D_s, N =", N)
    Tinv = explicit_t_inverse(N, q, H)
    require(matmul(Tm, Tinv) == eye(N), "T7: explicit T^-1 wrong, N =", N)
    Linv = matmul(matmul(diag([inv(sign(j) * pow(q, comb(j, 2), P)) for j in range(N)]), Tinv), diag([inv(h) for h in H]))
    require(matmul(L, Linv) == eye(N), "T7: L^-1 wrong, N =", N)
    Vinv = matmul(matmul(transpose(Linv), diag(Dl)), Linv)
    require(matmul(V, Vinv) == eye(N), "T7: V^-1 != L^-T Delta L^-1, N =", N)
    # ICZT round trip: X = V diag(A^-n) x  ->  x = diag(A^n) V^-1 X
    A = random.randrange(2, P)
    x = [random.randrange(P) for _ in range(N)]
    y = [x[n] * inv(pow(A, n, P)) % P for n in range(N)]
    X = [sum(V[k][n] * y[n] for n in range(N)) % P for k in range(N)]
    yy = [sum(Vinv[n][k] * X[k] for k in range(N)) % P for n in range(N)]
    require([yy[n] * pow(A, n, P) % P for n in range(N)] == x, "T7: ICZT round trip failed, N =", N)


def check_compact(N, q):
    """Design §6.2 execution form: V^-1 = D_H^-1 (T^-1)^T diag((-1)^i q^{-C(i,2)} H_i) T^-1 D_H^-1."""
    H = h_products(N, q)
    Tinv = explicit_t_inverse(N, q, H)
    mid = diag([sign(i) * inv(pow(q, comb(i, 2), P)) * H[i] % P for i in range(N)])
    DHi = diag([inv(h) for h in H])
    Vinv = matmul(matmul(matmul(matmul(DHi, transpose(Tinv)), mid), Tinv), DHi)
    V = [[pow(q, i * j, P) for j in range(N)] for i in range(N)]
    require(matmul(V, Vinv) == eye(N), "T7: compact V^-1 wrong, N =", N)


# ---------------------------------------------------------------- T8: WHT orderings
def bitrev(x, k):
    return int(format(x, f"0{k}b")[::-1], 2) if k else 0


def check_wht_orderings(k):
    N = 1 << k
    Hn = [[-1 if bin(r & c).count("1") % 2 else 1 for c in range(N)] for r in range(N)]

    def sign_changes(row):
        return sum(row[i] != row[i + 1] for i in range(N - 1))

    for s in range(N):
        require(sign_changes(Hn[bitrev(s ^ (s >> 1), k)]) == s, "T8: sequency row, N =", N, "s =", s)

    def rademacher(i, c):  # R_i for i = 1..k; R_1 reads the most significant bit of c
        return -1 if (c >> (k - i)) & 1 else 1

    for p_ in range(N):
        wal = [1] * N
        for i in range(k):
            if (p_ >> i) & 1:
                wal = [w * rademacher(i + 1, c) for c, w in enumerate(wal)]
        require(wal == Hn[bitrev(p_, k)], "T8: Paley row, N =", N, "p =", p_)


def main():
    random.seed(7)
    for N in range(1, 17):
        check_lemma_6_2(N, random.randrange(2, P))  # generic geometric nodes
    dft_sizes = [N for N in range(1, 17) if (P - 1) % N == 0]
    for N in dft_sizes:
        check_lemma_6_2(N, pow(3, (P - 1) // N, P))  # q = primitive N-th root (DFT case)
    print(
        "T7 (a) Lemma 6.2: V = L Delta^-1 L^T, L = D_H T D_s, explicit T^-1 (Euler), "
        "V^-1 = L^-T Delta L^-1, ICZT round trip: OK for N = 1..16 (generic q) and "
        f"N = {', '.join(map(str, dft_sizes))} (q a primitive N-th root)"
    )
    for k in range(1, 6):
        check_wht_orderings(k)
    print("T8 WHT orderings: sequency s -> natural bitrev(gray(s)); Paley p -> natural bitrev(p): OK for N = 2..32")
    for N in range(1, 17):
        check_compact(N, random.randrange(2, P))
    print("T7 (c) compact V^-1 = D_H^-1 (T^-1)^T diag((-1)^i q^-C(i,2) H_i) T^-1 D_H^-1: OK for N = 1..16")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckFailed as err:
        print(f"CHECK FAILED: {err}", file=sys.stderr)
        sys.exit(1)
