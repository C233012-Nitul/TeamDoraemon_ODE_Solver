import ast
import math
import re
import time

ALLOWED_MATH = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "pi": math.pi,
    "e": math.e,
}


def sanitize_math_string(expr: str) -> str:
    """Normalizes common math notation (^, ln, implicit multiplication) into valid Python syntax."""
    s = expr.strip()
    s = s.replace("^", "**")
    s = re.sub(r"\bln\s*\(", "log(", s)
    s = re.sub(r"(\d)\s*([ty\(])", r"\1*\2", s)
    s = re.sub(r"(\d)\s*(sin|cos|tan|exp|sqrt|log|log10|abs|pi|e)\b", r"\1*\2", s)
    s = re.sub(r"\)\s*\(", ")*(", s)
    s = re.sub(r"\)\s*([ty])", r")*\1", s)
    return s


def validate_expression(expr_str: str):
    """AST-based safety check to block unsafe Python builtins/attributes."""
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in '{expr_str}': {exc.msg}") from exc

    allowed_nodes = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name,
        ast.Load, ast.Constant, ast.Subscript, ast.Index, ast.Slice,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
        ast.UAdd, ast.USub,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"Disallowed syntax element: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in ALLOWED_MATH and node.id not in ("t", "y"):
            raise ValueError(
                f"Unknown variable/function '{node.id}'. Use 't', 'y' (or 'y[0], y[1]...'), and math functions."
            )


def compile_rhs(expr_list: list[str]):
    """Compiles 1 or more RHS string expressions into a pure-Python f(t, y) function."""
    cleaned = [sanitize_math_string(e) for e in expr_list if e.strip()]
    if not cleaned:
        raise ValueError("Please enter at least one differential equation.")

    compiled_codes = []
    for expr in cleaned:
        validate_expression(expr)
        compiled_codes.append(compile(expr, "<ode_rhs>", "eval"))

    dim = len(compiled_codes)

    def f(t: float, y: list[float]) -> list[float]:
        y_ctx = y[0] if dim == 1 else y
        local_env = {"t": float(t), "y": y_ctx}
        res = []
        for code in compiled_codes:
            try:
                val = float(eval(code, {"__builtins__": {}}, {**ALLOWED_MATH, **local_env}))
            except ZeroDivisionError as exc:
                raise ValueError(f"Division by zero singularity at t={t:.6g}, y={y}") from exc
            except OverflowError as exc:
                raise ValueError(f"Numerical overflow at t={t:.6g}, y={y}") from exc
            except ValueError as exc:
                raise ValueError(f"Math domain error at t={t:.6g}, y={y}: {exc}") from exc

            if not math.isfinite(val):
                raise ValueError(f"Non-finite derivative encountered at t={t:.6g}, y={y}")
            res.append(val)
        return res

    return f, dim


def compile_analytical_expr(expr_list: list[str]):
    """Compiles optional user-entered analytical reference expressions y_ref(t)."""
    cleaned = [sanitize_math_string(e) for e in expr_list if e.strip()]
    if not cleaned:
        return None

    compiled_codes = []
    for expr in cleaned:
        validate_expression(expr)
        compiled_codes.append(compile(expr, "<ode_analytical>", "eval"))

    def analytical_fn(t: float) -> list[float]:
        local_env = {"t": float(t)}
        res = []
        for code in compiled_codes:
            val = float(eval(code, {"__builtins__": {}}, {**ALLOWED_MATH, **local_env}))
            res.append(val)
        return res

    return analytical_fn


def vec_add(a: list[float], b: list[float], scale_b: float = 1.0) -> list[float]:
    return [ai + scale_b * bi for ai, bi in zip(a, b)]


def solve_ode(
    f,
    t_span: tuple[float, float],
    y0: list[float],
    h: float,
    method: str = "RK4",
    max_steps: int = 200_000,
    blowup_limit: float = 1e12,
) -> dict:
    """
    Independent pure-Python implementations of Euler, Heun (RK2), and Classical RK4.
    Shortens the final step automatically to hit t_end exactly.
    Records intermediate stages (k1, k2, k3, k4) and execution time.
    """
    t0, t_end = float(t_span[0]), float(t_span[1])
    if t_end <= t0:
        raise ValueError("End time t_end must be strictly greater than start time t0.")
    if h <= 0:
        raise ValueError("Step size h must be positive.")

    y_curr = [float(v) for v in y0]
    dim = len(y_curr)

    est_steps = int(math.ceil((t_end - t0) / h))
    if est_steps > max_steps:
        raise ValueError(f"Requested steps ({est_steps}) exceed limit ({max_steps}). Increase h.")

    t_list = [t0]
    y_list = [list(y_curr)]
    h_actual_list = []
    stages_list = []
    rhs_evals = 0
    warning_msg = None

    t_curr = t0
    start_perf = time.perf_counter()

    try:
        while t_curr < t_end - 1e-14:
            step_h = min(h, t_end - t_curr)
            if t_curr + step_h >= t_end - 1e-14:
                step_h = t_end - t_curr

            if method == "Euler":
                k1 = f(t_curr, y_curr)
                rhs_evals += 1
                y_next = vec_add(y_curr, k1, step_h)
                stage_info = {"k1": list(k1)}

            elif method == "Heun":
                k1 = f(t_curr, y_curr)
                k2 = f(t_curr + step_h, vec_add(y_curr, k1, step_h))
                rhs_evals += 2
                y_next = [
                    y_curr[i] + 0.5 * step_h * (k1[i] + k2[i])
                    for i in range(dim)
                ]
                stage_info = {"k1": list(k1), "k2": list(k2)}

            elif method == "RK4":
                k1 = f(t_curr, y_curr)
                k2 = f(t_curr + 0.5 * step_h, vec_add(y_curr, k1, 0.5 * step_h))
                k3 = f(t_curr + 0.5 * step_h, vec_add(y_curr, k2, 0.5 * step_h))
                k4 = f(t_curr + step_h, vec_add(y_curr, k3, step_h))
                rhs_evals += 4
                y_next = [
                    y_curr[i] + (step_h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
                    for i in range(dim)
                ]
                stage_info = {
                    "k1": list(k1),
                    "k2": list(k2),
                    "k3": list(k3),
                    "k4": list(k4),
                }
            else:
                raise ValueError(f"Unknown method: {method}")

            if not all(math.isfinite(v) for v in y_next) or max(abs(v) for v in y_next) > blowup_limit:
                warning_msg = (
                    f"Numerical instability/overflow at t={t_curr + step_h:.6g} "
                    f"(|y| exceeded {blowup_limit:.1e}). Integration halted early."
                )
                break

            t_curr = t_curr + step_h
            y_curr = y_next
            t_list.append(t_curr)
            y_list.append(list(y_curr))
            h_actual_list.append(step_h)
            stages_list.append(stage_info)

    except ValueError as err:
        warning_msg = str(err)

    exec_time_ms = (time.perf_counter() - start_perf) * 1000.0

    return {
        "method": method,
        "t": t_list,
        "y": y_list,
        "h_nominal": h,
        "h_actual": h_actual_list,
        "stages": stages_list,
        "steps": len(h_actual_list),
        "rhs_evals": rhs_evals,
        "exec_time_ms": exec_time_ms,
        "warning": warning_msg,
        "dim": dim,
    }


def compute_reference(f, t_eval: list[float], y0: list[float], analytical_fn=None):
    """
    Returns (y_ref, ref_type) evaluated at t_eval.
    Uses exact analytical function if available; otherwise ultra-fine RK4 reference (h <= 1e-4).
    """
    if analytical_fn is not None:
        y_ref = [list(analytical_fn(ti)) for ti in t_eval]
        return y_ref, "Exact Analytical"

    # Pure-Python high-precision RK4 reference on fine substeps
    t0, t_end = t_eval[0], t_eval[-1]
    fine_h = min(1e-3, (t_end - t0) / 4000.0)
    y_curr = [float(v) for v in y0]
    dim = len(y_curr)
    t_curr = t0

    y_ref = [list(y_curr)]
    for target_t in t_eval[1:]:
        while t_curr < target_t - 1e-14:
            sh = min(fine_h, target_t - t_curr)
            if t_curr + sh >= target_t - 1e-14:
                sh = target_t - t_curr
            k1 = f(t_curr, y_curr)
            k2 = f(t_curr + 0.5 * sh, vec_add(y_curr, k1, 0.5 * sh))
            k3 = f(t_curr + 0.5 * sh, vec_add(y_curr, k2, 0.5 * sh))
            k4 = f(t_curr + sh, vec_add(y_curr, k3, sh))
            y_curr = [
                y_curr[i] + (sh / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
                for i in range(dim)
            ]
            t_curr += sh
        y_ref.append(list(y_curr))

    return y_ref, "High-Precision RK4 Reference"


def compute_error_metrics(y_num: list[list[float]], y_ref: list[list[float]]) -> dict:
    """Computes pointwise absolute error, relative error, Max Error, and RMSE."""
    n = min(len(y_num), len(y_ref))
    abs_errs = []
    rel_errs = []

    for idx in range(n):
        yn = y_num[idx]
        yr = y_ref[idx]
        err_norm = math.sqrt(sum((a - b) ** 2 for a, b in zip(yn, yr)))
        ref_norm = math.sqrt(sum(b ** 2 for b in yr))
        abs_errs.append(err_norm)
        rel_errs.append(err_norm / ref_norm if ref_norm > 1e-12 else float("nan"))

    max_err = max(abs_errs) if abs_errs else 0.0
    rmse = math.sqrt(sum(e * e for e in abs_errs) / len(abs_errs)) if abs_errs else 0.0

    return {
        "abs_err_series": abs_errs,
        "rel_err_series": rel_errs,
        "max_error": max_err,
        "rmse": rmse,
        "final_error": abs_errs[-1] if abs_errs else 0.0,
        "truncated": len(y_num) < len(y_ref),
    }


def amplification_factors(z: complex) -> dict:
    """Computes |R(z)| for Euler, Heun, and Classical RK4."""
    r_e = abs(1.0 + z)
    r_h = abs(1.0 + z + (z ** 2) / 2.0)
    r_4 = abs(1.0 + z + (z ** 2) / 2.0 + (z ** 3) / 6.0 + (z ** 4) / 24.0)
    return {"Euler": r_e, "Heun": r_h, "RK4": r_4}