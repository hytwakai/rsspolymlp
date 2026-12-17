from types import SimpleNamespace

import numpy as np


def minimize_bfgs(
    fun,
    x0,
    jac,
    gtol=1e-5,
    maxiter=1000,
    c1=1e-4,
    amax=0.1,
    disp=False,
):
    """
    Minimization using the BFGS algorithm with Armijo backtracking line search.
    """

    xk = np.asarray(x0, dtype=float).flatten()
    N = len(xk)

    E = np.eye(N)
    Hk = E.copy()

    k = 0
    nfev = 0
    njev = 0

    fk = fun(xk)
    nfev += 1

    gk = jac(xk)
    njev += 1

    alpha_min = 1e-8
    alpha_error = False
    while np.linalg.norm(gk, ord=np.inf) > gtol and k < maxiter:
        pk = -Hk @ gk

        # Ensure descent direction
        if np.dot(gk, pk) >= 0:
            Hk = E.copy()
            pk = -gk

        pk_norm = np.linalg.norm(pk, ord=2)
        alpha0 = min(1.0, amax / pk_norm)

        # Armijo backtracking line search
        gTp = np.dot(gk, pk)
        alpha = alpha0
        while alpha > alpha_min:
            x_new = xk + alpha * pk
            f_new = fun(x_new)
            nfev += 1

            if f_new <= fk + c1 * alpha * gTp:
                break

            denom = 2.0 * (f_new - fk - alpha * gTp)
            if denom > 0:
                alpha_new = -gTp * alpha**2 / denom
                alpha = np.minimum(alpha_new, 0.5 * alpha)
            else:
                alpha *= 0.5

        else:
            alpha_error = True
            break

        # BFGS update
        sk = x_new - xk
        g_new = jac(x_new)
        njev += 1

        yk = g_new - gk
        ys = np.dot(yk, sk)
        if ys > np.finfo(float).eps * np.linalg.norm(yk) * np.linalg.norm(sk):
            rho = 1.0 / ys
            A1 = E - rho * np.outer(sk, yk)
            A2 = E - rho * np.outer(yk, sk)
            Hk = A1 @ Hk @ A2 + rho * np.outer(sk, sk)

        xk = x_new
        fk = f_new
        gk = g_new

        k += 1

    success = np.linalg.norm(gk, ord=np.inf) <= gtol

    if disp:
        if alpha_error:
            print("Line search alpha is nearly zero.")
        elif success:
            print("Optimization terminated successfully.")
        else:
            print("Maximum number of iterations has been exceeded.")
        print(f"         Current function value: {fk:f}")
        print(f"         Iterations: {k:d}")
        print(f"         Function evaluations: {nfev:d}")
        print(f"         Gradient evaluations: {njev:d}")

    return SimpleNamespace(
        x=xk,
        fun=fk,
        jac=gk,
        hess_inv=Hk,
        nit=k,
        nfev=nfev,
        njev=njev,
        success=success,
    )
