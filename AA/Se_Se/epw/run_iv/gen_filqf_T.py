#!/usr/bin/env python3
# Intervalley q-patches around K=(1/3,1/3,0). Weight = 1/N^2 (correct uniform-BZ
# measure). Same scheme as gen_filqf.py; here we PUSH N at fixed physical extent
# (+-0.0667 = m/N = 1/15) to drive the Im[Sigma] quadrature to a plateau, and
# reuse g90 for the T-sweep.
def gen(N, m, fname):
    c = N // 3                      # K index on the N-grid (N divisible by 3)
    idx = range(c - m, c + m + 1)
    w = 1.0 / (N * N)
    pts = [(i / N, j / N) for i in idx for j in idx]
    with open(fname, "w") as f:
        f.write(f"{len(pts)} crystal\n")
        for qx, qy in pts:
            f.write(f"{qx:.8f} {qy:.8f} 0.00000000 {w:.10e}\n")
    print(f"{fname}: N={N}, +-{m}, extent +-{m/N:.4f}, {len(pts)} pts, w={w:.3e}")

gen(90,  6, "filqf_g90_e6.txt")    # extent +-0.0667 (reused for T-sweep)
gen(120, 8, "filqf_g120_e8.txt")   # extent +-0.0667 (grid check)
gen(150, 10,"filqf_g150_e10.txt")  # extent +-0.0667 (grid check)
