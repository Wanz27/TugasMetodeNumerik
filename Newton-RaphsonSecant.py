import numpy as np

# ---------- fungsi ----------
def f1(x, y): return x**2 + x*y - 10
def f2(x, y): return y + 3*x*y**2 - 57

def df1dx(x, y): return 2*x + y
def df1dy(x, y): return x
def df2dx(x, y): return 3*y**2
def df2dy(x, y): return 1 + 6*x*y

# ---------- Newton-Raphson (robust) ----------
def newton_raphson(x0, y0, tol=1e-6, max_iter=100):
    print("=== Newton-Raphson (robust) ===")
    for k in range(1, max_iter+1):
        J = np.array([[df1dx(x0,y0), df1dy(x0,y0)],
                      [df2dx(x0,y0), df2dy(x0,y0)]], dtype=float)
        F = np.array([f1(x0,y0), f2(x0,y0)], dtype=float)

        try:
            delta = np.linalg.solve(J, -F)   # prefer exact solve
        except np.linalg.LinAlgError:
            # fallback: use pseudo-inverse if J is singular or near-singular
            delta = -np.linalg.pinv(J).dot(F)

        x1, y1 = x0 + delta[0], y0 + delta[1]
        err = np.linalg.norm(delta, np.inf)
        print(f"Iter {k:2d}: x={x1:.12f}, y={y1:.12f}, step_inf={err:.2e}")

        if err < tol:
            print("Newton konvergen pada iterasi", k)
            return x1, y1, k
        x0, y0 = x1, y1

    print("Newton: tidak konvergen dalam batas iterasi")
    return x0, y0, max_iter

# ---------- Secant (2D) dengan fallback pinv ----------
def secant_2d(x0, y0, x1, y1, tol=1e-6, max_iter=100):
    """
    Implementasi secant multivariat: aproksimasi Jacobian dengan rank-1 formula
    J_approx = outer(dF, dX) / (dX . dX)
    Jika J_approx singular/ill-conditioned, gunakan pseudo-inverse.
    """
    print("\n=== Secant (2D) with safe fallback ===")
    for k in range(1, max_iter+1):
        F0 = np.array([f1(x0,y0), f2(x0,y0)], dtype=float)
        F1 = np.array([f1(x1,y1), f2(x1,y1)], dtype=float)
        dX = np.array([x1 - x0, y1 - y0], dtype=float)
        dF = F1 - F0

        # guard: jika perubahan sangat kecil, beri sedikit perturbasi
        if np.linalg.norm(dX) < 1e-12:
            dX += 1e-8

        denom = np.dot(dX, dX)
        if denom == 0:
            print("dX = 0, hentikan (perubahan nol).")
            return x1, y1, k-1

        # rank-1 approx Jacobian (may be singular)
        J_approx = np.outer(dF, dX) / denom

        # Try exact solve, else fallback to pinv
        F_current = F1
        try:
            delta = np.linalg.solve(J_approx, -F_current)
        except (np.linalg.LinAlgError, ValueError):
            # fallback: use pseudo-inverse to get least-squares step
            delta = -np.linalg.pinv(J_approx).dot(F_current)

        # If delta contains NaN or inf (unlikely), break
        if not np.all(np.isfinite(delta)):
            print(f"Iter {k}: delta contains NaN/Inf, stopping.")
            return x1, y1, k-1

        x2, y2 = x1 + float(delta[0]), y1 + float(delta[1])
        step_err = np.linalg.norm([x2 - x1, y2 - y1], np.inf)
        res_norm = np.linalg.norm([f1(x2,y2), f2(x2,y2)], 2)
        print(f"Iter {k:2d}: x={x2:.12f}, y={y2:.12f}, step_inf={step_err:.2e}, ||F||={res_norm:.2e}")

        if step_err < tol and res_norm < tol:
            print("Secant konvergen pada iterasi", k)
            return x2, y2, k

        # shift for next iter
        x0, y0, x1, y1 = x1, y1, x2, y2

    print("Secant: tidak konvergen dalam batas iterasi")
    return x1, y1, max_iter

# ---------- MAIN ----------
if __name__ == "__main__":
    tol = 1e-6
    # Newton initial guess (user-provided)
    x0, y0 = 1.5, 3.5
    xn, yn, itn = newton_raphson(x0, y0, tol=tol, max_iter=100)

    # Secant: use small symmetric perturbation around user guess
    dx = 1e-3
    xa, ya = x0 - dx, y0 - dx
    xb, yb = x0 + dx, y0 + dx
    xs, ys, its = secant_2d(xa, ya, xb, yb, tol=tol, max_iter=200)

    print("\n--- HASIL AKHIR ---")
    print(f"Newton: x={xn:.12f}, y={yn:.12f}, iter={itn}")
    print(f"Secant: x={xs:.12f}, y={ys:.12f}, iter={its}")
