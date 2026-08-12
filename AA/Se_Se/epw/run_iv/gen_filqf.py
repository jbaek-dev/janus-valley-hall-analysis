#!/usr/bin/env python3
# Generate q-restricted fine-grid patches around K=(1/3,1/3,0) for intervalley
# Im[Sigma] convergence study. Each q gets weight 1/N^2 (uniform-grid weight).
def gen(N, m, fname):
    c = N // 3                      # K index on the N-grid (N divisible by 3)
    idx = range(c - m, c + m + 1)
    w = 1.0 / (N * N)
    pts = [(i / N, j / N) for i in idx for j in idx]
    with open(fname, "w") as f:
        f.write(f"{len(pts)} crystal\n")
        for qx, qy in pts:
            f.write(f"{qx:.8f} {qy:.8f} 0.00000000 {w:.10e}\n")
    print(f"{fname}: N={N} grid, +-{m} patch, extent +-{m/N:.4f}, "
          f"{len(pts)} pts, w={w:.3e}")

gen(30, 2, "filqf_g30_e2.txt")   # baseline   extent +-0.0667
gen(60, 4, "filqf_g60_e4.txt")   # denser     extent +-0.0667
gen(90, 6, "filqf_g90_e6.txt")   # densest    extent +-0.0667
gen(60, 6, "filqf_g60_e6.txt")   # wider      extent +-0.1000
