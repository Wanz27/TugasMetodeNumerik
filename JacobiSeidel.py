import numpy as np

# ---------------------------------------------------
# Fungsi sistem persamaan non-linear
# ---------------------------------------------------
def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

# ---------------------------------------------------
# Fungsi iterasi (kombinasi g2A dan g1B)
# ---------------------------------------------------
def g2A(x, y):
    # dari f2(x, y) = 0 → y = (-1 + sqrt(1 + 684x)) / (6x)
    return (-1 + np.sqrt(1 + 684*x)) / (6*x)

def g1B(x, y):
    # dari f1(x, y) = 0 → x = 10 / (x + y)
    return 10 / (x + y)

# ---------------------------------------------------
# Iterasi Titik Tetap - Jacobi
# ---------------------------------------------------
def fixed_point_jacobi(x0, y0, eps=1e-6, max_iter=100):
    print("\n=== Iterasi Titik Tetap (Jacobi) - g2A & g1B ===")
    for k in range(1, max_iter + 1):
        x_new = g1B(x0, y0)
        y_new = g2A(x0, y0)
        err = np.sqrt(f1(x_new, y_new)**2 + f2(x_new, y_new)**2)
        print(f"Iter {k:2d}: x={x_new:.6f}, y={y_new:.6f}, ||F||={err:.6e}")
        if err < eps:
            print(f"Konvergen pada iterasi ke-{k}")
            break
        x0, y0 = x_new, y_new
    return x_new, y_new, k

# ---------------------------------------------------
# Iterasi Titik Tetap - Seidel
# ---------------------------------------------------
def fixed_point_seidel(x0, y0, eps=1e-6, max_iter=100):
    print("\n=== Iterasi Titik Tetap (Seidel) - g2A & g1B ===")
    for k in range(1, max_iter + 1):
        x_new = g1B(x0, y0)
        y_new = g2A(x_new, y0)  # gunakan x baru langsung
        err = np.sqrt(f1(x_new, y_new)**2 + f2(x_new, y_new)**2)
        print(f"Iter {k:2d}: x={x_new:.6f}, y={y_new:.6f}, ||F||={err:.6e}")
        if err < eps:
            print(f"Konvergen pada iterasi ke-{k}")
            break
        x0, y0 = x_new, y_new
    return x_new, y_new, k

# ---------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------
if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    eps = 1e-6
    max_iter = 100

    xj, yj, kj = fixed_point_jacobi(x0, y0, eps, max_iter)
    xs, ys, ks = fixed_point_seidel(x0, y0, eps, max_iter)

    print("\n--- HASIL AKHIR ---")
    print(f"Jacobi : x={xj:.6f}, y={yj:.6f}, iter={kj}")
    print(f"Seidel : x={xs:.6f}, y={ys:.6f}, iter={ks}")
