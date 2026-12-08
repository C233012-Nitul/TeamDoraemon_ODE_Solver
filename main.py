import csv
import math
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from solver import (
    compile_rhs,
    compile_analytical_expr,
    solve_ode,
    compute_reference,
    compute_error_metrics,
    amplification_factors,
)
from models import get_presets, build_mass_spring_damper, build_rlc_circuit

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


COLORS = {
    "Reference": "#111111",
    "Euler": "#E74C3C",
    "Heun": "#27AE60",
    "RK4": "#2980B9",
}


class OfflinePlotWidget(tk.Frame):
    """
    Hybrid plotting widget:
    - Uses Matplotlib + interactive NavigationToolbar2Tk if installed.
    - Falls back to a pure-Tkinter Canvas vector plotter if Matplotlib is absent (zero dependencies).
    """

    def __init__(self, master, **kwargs):
        super().__init__(master, bg="white", **kwargs)
        self.has_mpl = HAS_MPL
        if self.has_mpl:
            self.fig = Figure(figsize=(7.2, 4.3), dpi=100)
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=self)
            self.toolbar = NavigationToolbar2Tk(self.canvas, self)
            self.toolbar.update()
            self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        else:
            self.canvas = tk.Canvas(self, bg="white", highlightthickness=1, highlightbackground="#CCCCCC")
            self.canvas.pack(fill=tk.BOTH, expand=True)
            self._last_args = None
            self.canvas.bind("<Configure>", lambda _e: self._redraw_tk())

    def plot_series(self, series_list: list[dict], title: str, xlabel: str, ylabel: str, log_x=False, log_y=False):
        """
        series_list: list of dicts with keys:
          'x': list[float], 'y': list[float], 'label': str, 'color': str, 'dashed': bool, 'markers': bool
        """
        if self.has_mpl:
            self.ax.clear()
            for s in series_list:
                xs, ys = s["x"], s["y"]
                if not xs or not ys:
                    continue
                style = "--" if s.get("dashed") else "-"
                marker = "o" if s.get("markers") and len(xs) <= 120 else None
                self.ax.plot(
                    xs, ys, linestyle=style, marker=marker, markersize=4,
                    color=s.get("color", "#2980B9"), linewidth=1.8, label=s.get("label", "")
                )
            if log_x:
                self.ax.set_xscale("log")
            if log_y:
                self.ax.set_yscale("log")
            self.ax.set_title(title, fontsize=11, fontweight="bold")
            self.ax.set_xlabel(xlabel)
            self.ax.set_ylabel(ylabel)
            self.ax.grid(True, linestyle=":", alpha=0.6)
            if any(s.get("label") for s in series_list):
                self.ax.legend(loc="best", fontsize=8.5)
            self.fig.tight_layout()
            self.canvas.draw()
        else:
            self._last_args = (series_list, title, xlabel, ylabel, log_x, log_y)
            self._redraw_tk()

    def plot_stability(self, z_point: complex):
        """Draws the complex stability regions |R(z)| <= 1 for Euler, Heun, and RK4."""
        if self.has_mpl:
            self.ax.clear()
            # Parametric boundary tracing |R(z)| = 1 via grid contour without numpy
            nx, ny = 140, 140
            xs = [-3.5 + 4.5 * i / (nx - 1) for i in range(nx)]
            ys = [-3.5 + 7.0 * j / (ny - 1) for j in range(ny)]

            for m_name, col in [("Euler", COLORS["Euler"]), ("Heun", COLORS["Heun"]), ("RK4", COLORS["RK4"])]:
                grid = []
                for yv in ys:
                    row = []
                    for xv in xs:
                        r_val = amplification_factors(complex(xv, yv))[m_name]
                        row.append(r_val)
                    grid.append(row)
                cs = self.ax.contour(xs, ys, grid, levels=[1.0], colors=[col], linewidths=2.0)
                self.ax.plot([], [], color=col, linewidth=2.0, label=f"{m_name} |R(z)| = 1")

            self.ax.axhline(0, color="#888888", linewidth=0.8)
            self.ax.axvline(0, color="#888888", linewidth=0.8)
            self.ax.scatter([z_point.real], [z_point.imag], color="black", s=70, marker="x", zorder=5, label=f"z = {z_point.real:.3f}")
            self.ax.set_title("Absolute Stability Boundaries in Complex z-Plane (Interior is Stable)", fontsize=10, fontweight="bold")
            self.ax.set_xlabel("Re(z)")
            self.ax.set_ylabel("Im(z)")
            self.ax.set_aspect("equal", adjustable="box")
            self.ax.grid(True, linestyle=":", alpha=0.6)
            self.ax.legend(loc="upper left", fontsize=8.5)
            self.fig.tight_layout()
            self.canvas.draw()
        else:
            # Pure-Tkinter stability region renderer
            series_list = []
            for m_name, col in [("Euler", COLORS["Euler"]), ("Heun", COLORS["Heun"]), ("RK4", COLORS["RK4"])]:
                pts_x, pts_y = [], []
                for deg in range(0, 361, 3):
                    theta = math.radians(deg)
                    # Binary search radius r from origin along ray e^(i*theta) where |R(r*e^(i*theta))| = 1
                    lo, hi = 0.0, 3.5
                    for _ in range(22):
                        mid = 0.5 * (lo + hi)
                        z_try = complex(mid * math.cos(theta), mid * math.sin(theta))
                        if amplification_factors(z_try)[m_name] <= 1.0:
                            lo = mid
                        else:
                            hi = mid
                    if lo > 0.05:
                        pts_x.append(lo * math.cos(theta))
                        pts_y.append(lo * math.sin(theta))
                series_list.append({"x": pts_x, "y": pts_y, "label": f"{m_name} |R(z)|=1", "color": col})
            series_list.append({"x": [z_point.real], "y": [z_point.imag], "label": f"z={z_point.real:.2f}", "color": "#000000", "markers": True})
            self.plot_series(series_list, "Stability Regions |R(z)| <= 1", "Re(z)", "Im(z)")

    def _redraw_tk(self):
        if not self._last_args:
            return
        series_list, title, xlabel, ylabel, log_x, log_y = self._last_args
        c = self.canvas
        c.delete("all")
        w = max(c.winfo_width(), 400)
        h = max(c.winfo_height(), 300)
        pad_l, pad_r, pad_t, pad_b = 65, 25, 40, 48

        all_x, all_y = [], []
        for s in series_list:
            for xv, yv in zip(s["x"], s["y"]):
                if math.isfinite(xv) and math.isfinite(yv):
                    tx = math.log10(xv) if (log_x and xv > 0) else xv
                    ty = math.log10(yv) if (log_y and yv > 0) else yv
                    all_x.append(tx)
                    all_y.append(ty)

        if not all_x or not all_y:
            c.create_text(w // 2, h // 2, text="No finite data to display", fill="#555555")
            return

        xmin, xmax = min(all_x), max(all_x)
        ymin, ymax = min(all_y), max(all_y)
        if abs(xmax - xmin) < 1e-12:
            xmin -= 1.0
            xmax += 1.0
        if abs(ymax - ymin) < 1e-12:
            ymin -= 1.0
            ymax += 1.0
        ymargin = 0.08 * (ymax - ymin)
        ymin -= ymargin
        ymax += ymargin

        def to_px(xv, yv):
            tx = math.log10(xv) if (log_x and xv > 0) else xv
            ty = math.log10(yv) if (log_y and yv > 0) else yv
            px = pad_l + (tx - xmin) / (xmax - xmin) * (w - pad_l - pad_r)
            py = (h - pad_b) - (ty - ymin) / (ymax - ymin) * (h - pad_t - pad_b)
            return px, py

        # Grid & Axes
        c.create_rectangle(pad_l, pad_t, w - pad_r, h - pad_b, outline="#888888")
        for i in range(6):
            gx = pad_l + i * (w - pad_l - pad_r) / 5.0
            gy = pad_t + i * (h - pad_t - pad_b) / 5.0
            c.create_line(gx, pad_t, gx, h - pad_b, fill="#EEEEEE")
            c.create_line(pad_l, gy, w - pad_r, gy, fill="#EEEEEE")
            vx = xmin + i * (xmax - xmin) / 5.0
            vy = ymax - i * (ymax - ymin) / 5.0
            lbl_x = f"1e{vx:.1f}" if log_x else f"{vx:.3g}"
            lbl_y = f"1e{vy:.1f}" if log_y else f"{vy:.3g}"
            c.create_text(gx, h - pad_b + 14, text=lbl_x, font=("Arial", 8), fill="#333333")
            c.create_text(pad_l - 8, gy, text=lbl_y, anchor="e", font=("Arial", 8), fill="#333333")

        c.create_text(w // 2, 16, text=title, font=("Arial", 10, "bold"))
        c.create_text(w // 2, h - 12, text=xlabel, font=("Arial", 9))
        c.create_text(16, h // 2, text=ylabel, angle=90, font=("Arial", 9))

        # Curves
        leg_x = pad_l + 12
        leg_y = pad_t + 12
        for s in series_list:
            pts = []
            for xv, yv in zip(s["x"], s["y"]):
                if math.isfinite(xv) and math.isfinite(yv):
                    pts.append(to_px(xv, yv))
            col = s.get("color", "#2980B9")
            dash = (5, 4) if s.get("dashed") else None
            if len(pts) >= 2:
                flat = [coord for pt in pts for coord in pt]
                c.create_line(*flat, fill=col, width=2, dash=dash)
            if s.get("markers") and len(pts) <= 100:
                for px, py in pts:
                    c.create_oval(px - 3, py - 3, px + 3, py + 3, fill=col, outline=col)
            if s.get("label"):
                c.create_line(leg_x, leg_y, leg_x + 18, leg_y, fill=col, width=2, dash=dash)
                c.create_text(leg_x + 24, leg_y, text=s["label"], anchor="w", font=("Arial", 8))
                leg_y += 15


class ODESolverApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Interactive ODE Solver & Visualizer — CSE 4746 Numerical Methods Lab (Offline)")
        self.geometry("1240x780")
        self.minsize(1024, 680)

        self.presets = get_presets()
        self.results = {}
        self.state_names = ["y"]
        self.state_units = [""]
        self.dim = 1
        self.rhs_fn = None
        self.analytical_fn = None
        self.t_dense = []
        self.ref_dense = None
        self.ref_source = ""

        self._build_layout()
        self._on_mode_change()
        self.run_simulation()

    def _build_layout(self):
        # Top Header Banner
        header = tk.Frame(self, bg="#1B2631", height=44)
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text="Interactive ODE Solver & Visualizer for Engineering Problems  |  Team Doraemon (CSE 4746)",
            bg="#1B2631", fg="white", font=("Segoe UI", 11, "bold"), padx=14, pady=9
        ).pack(side=tk.LEFT)
        # Main Split Container
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Left Control Sidebar
        sidebar = ttk.Frame(paned, width=340)
        paned.add(sidebar, weight=0)

        # 1. Mode Selection
        lf_mode = ttk.LabelFrame(sidebar, text="1. Problem / Model Selection", padding=8)
        lf_mode.pack(fill=tk.X, pady=(0, 6))

        self.mode_var = tk.StringVar(value="Benchmark Presets")
        for m_opt in ["Benchmark Presets", "Mass-Spring-Damper", "Series RLC Circuit", "Custom ODE / System"]:
            ttk.Radiobutton(
                lf_mode, text=m_opt, variable=self.mode_var, value=m_opt, command=self._on_mode_change
            ).pack(anchor="w", pady=1)

        # Dynamic Parameter Frame
        self.param_frame = ttk.LabelFrame(sidebar, text="2. Equations & Parameters", padding=8)
        self.param_frame.pack(fill=tk.X, pady=(0, 6))

        # Common Integration Interval & Step Size
        lf_step = ttk.LabelFrame(sidebar, text="3. Time Domain & Step Size", padding=8)
        lf_step.pack(fill=tk.X, pady=(0, 6))

        row_t = ttk.Frame(lf_step)
        row_t.pack(fill=tk.X, pady=2)
        ttk.Label(row_t, text="t0:").pack(side=tk.LEFT)
        self.t0_var = tk.StringVar(value="0.0")
        ttk.Entry(row_t, textvariable=self.t0_var, width=9).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(row_t, text="t_end:").pack(side=tk.LEFT)
        self.tend_var = tk.StringVar(value="2.0")
        ttk.Entry(row_t, textvariable=self.tend_var, width=9).pack(side=tk.LEFT, padx=4)

        row_h = ttk.Frame(lf_step)
        row_h.pack(fill=tk.X, pady=4)
        ttk.Label(row_h, text="Step size h:").pack(side=tk.LEFT)
        self.h_var = tk.StringVar(value="0.1")
        ttk.Entry(row_h, textvariable=self.h_var, width=12).pack(side=tk.LEFT, padx=6)

        # Methods Checkboxes
        lf_meth = ttk.LabelFrame(sidebar, text="4. Numerical Algorithms", padding=8)
        lf_meth.pack(fill=tk.X, pady=(0, 6))
        self.use_euler = tk.BooleanVar(value=True)
        self.use_heun = tk.BooleanVar(value=True)
        self.use_rk4 = tk.BooleanVar(value=True)
        ttk.Checkbutton(lf_meth, text="Explicit Euler (Order 1)", variable=self.use_euler).pack(anchor="w")
        ttk.Checkbutton(lf_meth, text="Improved Euler / Heun (Order 2)", variable=self.use_heun).pack(anchor="w")
        ttk.Checkbutton(lf_meth, text="Classical RK4 (Order 4)", variable=self.use_rk4).pack(anchor="w")

        # Run & Export Buttons
        btn_run = tk.Button(
            sidebar, text="RUN SOLVER & UPDATE PLOTS", bg="#1F618D", fg="white",
            font=("Segoe UI", 10, "bold"), pady=7, command=self.run_simulation
        )
        btn_run.pack(fill=tk.X, pady=(4, 4))

        btn_csv = ttk.Button(sidebar, text="Export Solution Table to CSV...", command=self.export_csv)
        btn_csv.pack(fill=tk.X)

        # Right Notebook Tabs
        right_area = ttk.Frame(paned)
        paned.add(right_area, weight=1)

        self.info_var = tk.StringVar(value="")
        tk.Label(
            right_area, textvariable=self.info_var, bg="#EBF5FB", fg="#1B4F72",
            anchor="w", justify="left", padx=10, pady=6, font=("Segoe UI", 9)
        ).pack(fill=tk.X, pady=(0, 5))

        self.notebook = ttk.Notebook(right_area)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_sim = ttk.Frame(self.notebook)
        self.tab_phase = ttk.Frame(self.notebook)
        self.tab_stages = ttk.Frame(self.notebook)
        self.tab_err = ttk.Frame(self.notebook)
        self.tab_stab = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_sim, text=" 1. Solution Curves ")
        self.notebook.add(self.tab_phase, text=" 2. Phase Portrait (2D) ")
        self.notebook.add(self.tab_stages, text=" 3. Step-by-Step Stages (k1..k4) ")
        self.notebook.add(self.tab_err, text=" 4. Error & Convergence Lab ")
        self.notebook.add(self.tab_stab, text=" 5. Stability Analysis ")

        self._build_tab_sim()
        self._build_tab_phase()
        self._build_tab_stages()
        self._build_tab_err()
        self._build_tab_stab()

    # ---------------- Dynamic Sidebar Inputs ----------------
    def _clear_param_frame(self):
        for w in self.param_frame.winfo_children():
            w.destroy()

    def _on_mode_change(self):
        self._clear_param_frame()
        mode = self.mode_var.get()

        if mode == "Benchmark Presets":
            ttk.Label(self.param_frame, text="Select Preset:").pack(anchor="w")
            self.preset_var = tk.StringVar(value=list(self.presets.keys())[0])
            cb = ttk.Combobox(
                self.param_frame, textvariable=self.preset_var,
                values=list(self.presets.keys()), state="readonly", width=34
            )
            cb.pack(fill=tk.X, pady=3)
            cb.bind("<<ComboboxSelected>>", lambda _e: self._load_preset_defaults())

            self.y0_vars = []
            self.preset_y0_frame = ttk.Frame(self.param_frame)
            self.preset_y0_frame.pack(fill=tk.X, pady=3)
            self._load_preset_defaults()

        elif mode == "Mass-Spring-Damper":
            self.msd_vars = {}
            fields = [
                ("Mass m (kg):", "m", "1.0"),
                ("Damper c (N·s/m):", "c", "0.5"),
                ("Spring k (N/m):", "k", "4.0"),
                ("Force F(t):", "f", "0.0"),
                ("Initial x(0) [m]:", "x0", "1.0"),
                ("Initial v(0) [m/s]:", "v0", "0.0"),
            ]
            for lbl, key, default in fields:
                r = ttk.Frame(self.param_frame)
                r.pack(fill=tk.X, pady=2)
                ttk.Label(r, text=lbl, width=18).pack(side=tk.LEFT)
                v = tk.StringVar(value=default)
                self.msd_vars[key] = v
                ttk.Entry(r, textvariable=v, width=15).pack(side=tk.LEFT)
            self.t0_var.set("0.0")
            self.tend_var.set("10.0")
            self.h_var.set("0.05")

        elif mode == "Series RLC Circuit":
            self.rlc_vars = {}
            fields = [
                ("Resistance R (Ω):", "r", "2.0"),
                ("Inductance L (H):", "l", "0.5"),
                ("Capacitance C (F):", "c", "0.2"),
                ("Voltage V(t):", "v", "5.0"),
                ("Initial q(0) [C]:", "q0", "0.0"),
                ("Initial i(0) [A]:", "i0", "0.0"),
            ]
            for lbl, key, default in fields:
                r = ttk.Frame(self.param_frame)
                r.pack(fill=tk.X, pady=2)
                ttk.Label(r, text=lbl, width=18).pack(side=tk.LEFT)
                v = tk.StringVar(value=default)
                self.rlc_vars[key] = v
                ttk.Entry(r, textvariable=v, width=15).pack(side=tk.LEFT)
            self.t0_var.set("0.0")
            self.tend_var.set("6.0")
            self.h_var.set("0.02")

        else:  # Custom ODE / System
            r_dim = ttk.Frame(self.param_frame)
            r_dim.pack(fill=tk.X, pady=2)
            ttk.Label(r_dim, text="System Dimension:").pack(side=tk.LEFT)
            self.custom_dim_var = tk.StringVar(value="1")
            cb_d = ttk.Combobox(
                r_dim, textvariable=self.custom_dim_var, values=["1", "2", "3", "4"], state="readonly", width=6
            )
            cb_d.pack(side=tk.LEFT, padx=6)
            cb_d.bind("<<ComboboxSelected>>", lambda _e: self._rebuild_custom_fields())

            self.custom_fields_frame = ttk.Frame(self.param_frame)
            self.custom_fields_frame.pack(fill=tk.X, pady=3)
            self._rebuild_custom_fields()

    def _load_preset_defaults(self):
        cfg = self.presets[self.preset_var.get()]
        self.t0_var.set(str(cfg["t_span"][0]))
        self.tend_var.set(str(cfg["t_span"][1]))
        self.h_var.set(str(cfg["default_h"]))

        for w in self.preset_y0_frame.winfo_children():
            w.destroy()
        self.y0_vars = []
        for idx, s_name in enumerate(cfg["state_names"]):
            r = ttk.Frame(self.preset_y0_frame)
            r.pack(fill=tk.X, pady=2)
            ttk.Label(r, text=f"Initial {s_name}(t0):", width=20).pack(side=tk.LEFT)
            v = tk.StringVar(value=str(cfg["y0"][idx]))
            self.y0_vars.append(v)
            ttk.Entry(r, textvariable=v, width=12).pack(side=tk.LEFT)

    def _rebuild_custom_fields(self):
        for w in self.custom_fields_frame.winfo_children():
            w.destroy()
        d = int(self.custom_dim_var.get())
        self.custom_eq_vars = []
        self.custom_y0_vars = []
        self.custom_ref_vars = []

        ttk.Label(
            self.custom_fields_frame,
            text="Syntax: t, y (or y[0], y[1]...), ^ or **, sin, cos, exp, ln",
            font=("Segoe UI", 8), foreground="#555555"
        ).pack(anchor="w")

        for i in range(d):
            default_eq = "-2*y" if d == 1 else (f"y[{i+1}]" if i < d - 1 else "-4*y[0] - 0.5*y[1]")
            r1 = ttk.Frame(self.custom_fields_frame)
            r1.pack(fill=tk.X, pady=1)
            ttk.Label(r1, text=f"dy[{i}]/dt =", width=10).pack(side=tk.LEFT)
            eq_v = tk.StringVar(value=default_eq)
            self.custom_eq_vars.append(eq_v)
            ttk.Entry(r1, textvariable=eq_v, width=22).pack(side=tk.LEFT)

            r2 = ttk.Frame(self.custom_fields_frame)
            r2.pack(fill=tk.X, pady=1)
            ttk.Label(r2, text=f"y[{i}](t0) =", width=10).pack(side=tk.LEFT)
            y0_v = tk.StringVar(value="1.0" if i == 0 else "0.0")
            self.custom_y0_vars.append(y0_v)
            ttk.Entry(r2, textvariable=y0_v, width=10).pack(side=tk.LEFT)

            ttk.Label(r2, text=" Exact:", width=6).pack(side=tk.LEFT)
            ref_v = tk.StringVar(value="")
            self.custom_ref_vars.append(ref_v)
            ttk.Entry(r2, textvariable=ref_v, width=11).pack(side=tk.LEFT)

    # ---------------- Build Tabs ----------------
    def _build_tab_sim(self):
        top = ttk.Frame(self.tab_sim, padding=5)
        top.pack(fill=tk.X)
        ttk.Label(top, text="State Variable to Plot:").pack(side=tk.LEFT)
        self.plot_state_var = tk.StringVar(value="0: y")
        self.cb_plot_state = ttk.Combobox(top, textvariable=self.plot_state_var, state="readonly", width=25)
        self.cb_plot_state.pack(side=tk.LEFT, padx=8)
        self.cb_plot_state.bind("<<ComboboxSelected>>", lambda _e: self._refresh_solution_plot())

        self.plot_sol_widget = OfflinePlotWidget(self.tab_sim)
        self.plot_sol_widget.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _build_tab_phase(self):
        self.phase_note = ttk.Label(
            self.tab_phase,
            text="Phase-plane trajectory (y[0] vs y[1]) for 2-dimensional coupled systems.",
            padding=6
        )
        self.phase_note.pack(anchor="w")
        self.plot_phase_widget = OfflinePlotWidget(self.tab_phase)
        self.plot_phase_widget.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _build_tab_stages(self):
        ctrl = ttk.Frame(self.tab_stages, padding=8)
        ctrl.pack(fill=tk.X)
        ttk.Label(ctrl, text="Inspect Method:").pack(side=tk.LEFT)
        self.insp_method_var = tk.StringVar(value="RK4")
        self.cb_insp_method = ttk.Combobox(ctrl, textvariable=self.insp_method_var, state="readonly", width=12)
        self.cb_insp_method.pack(side=tk.LEFT, padx=8)
        self.cb_insp_method.bind("<<ComboboxSelected>>", lambda _e: self._update_stage_inspector())

        ttk.Label(ctrl, text="Step Index n:").pack(side=tk.LEFT, padx=(12, 4))
        self.step_scale = tk.Scale(
            ctrl, from_=0, to=0, orient=tk.HORIZONTAL, length=340, command=lambda _v: self._update_stage_inspector()
        )
        self.step_scale.pack(side=tk.LEFT)

        self.stage_text = tk.Text(self.tab_stages, font=("Consolas", 10), bg="#FDFEFE", padx=12, pady=10)
        self.stage_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _build_tab_err(self):
        top = ttk.Frame(self.tab_err, padding=6)
        top.pack(fill=tk.X)
        ttk.Button(
            top, text="Run Step-Size Refinement Experiment (h, h/2, h/4, h/8)", command=self.run_refinement
        ).pack(side=tk.LEFT)
        self.ref_mode_lbl = ttk.Label(top, text="", padding=(12, 0))
        self.ref_mode_lbl.pack(side=tk.LEFT)

        cols = ("Method", "h", "Steps", "RHS Evals", "Max Error", "RMSE", "Observed Order p", "Time (ms)")
        self.err_tree = ttk.Treeview(self.tab_err, columns=cols, show="headings", height=11)
        for col in cols:
            self.err_tree.heading(col, text=col)
            self.err_tree.column(col, width=105, anchor="center")
        self.err_tree.pack(fill=tk.X, padx=6, pady=4)

        self.plot_conv_widget = OfflinePlotWidget(self.tab_err)
        self.plot_conv_widget.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

    def _build_tab_stab(self):
        top = ttk.Frame(self.tab_stab, padding=8)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Eigenvalue λ:").pack(side=tk.LEFT)
        self.lam_var = tk.StringVar(value="-100.0")
        ttk.Entry(top, textvariable=self.lam_var, width=10).pack(side=tk.LEFT, padx=(4, 14))

        ttk.Label(top, text="Step size h:").pack(side=tk.LEFT)
        self.stab_h_var = tk.StringVar(value="0.025")
        ttk.Entry(top, textvariable=self.stab_h_var, width=10).pack(side=tk.LEFT, padx=(4, 14))

        ttk.Button(top, text="Evaluate Stability |R(z)|", command=self.update_stability).pack(side=tk.LEFT)

        self.stab_status_lbl = tk.Label(
            self.tab_stab, text="", font=("Consolas", 10), bg="#F8F9F9", anchor="w", justify="left", padx=10, pady=6
        )
        self.stab_status_lbl.pack(fill=tk.X, padx=8)

        self.plot_stab_widget = OfflinePlotWidget(self.tab_stab)
        self.plot_stab_widget.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

    # ---------------- Core Execution Logic ----------------
    def _gather_problem_config(self):
        mode = self.mode_var.get()
        t0 = float(self.t0_var.get())
        t_end = float(self.tend_var.get())
        h = float(self.h_var.get())

        if mode == "Benchmark Presets":
            cfg = self.presets[self.preset_var.get()]
            equations = cfg["equations"]
            self.state_names = cfg["state_names"]
            self.state_units = cfg["state_units"]
            y0 = [float(v.get()) for v in self.y0_vars]
            self.analytical_fn = cfg["analytical"]
            if cfg["lambda_val"] is not None:
                self.lam_var.set(str(cfg["lambda_val"]))
                self.stab_h_var.set(str(h))
            desc = f"[{cfg['category']}] {cfg['description']}"

        elif mode == "Mass-Spring-Damper":
            m = float(self.msd_vars["m"].get())
            c = float(self.msd_vars["c"].get())
            k = float(self.msd_vars["k"].get())
            f_expr = self.msd_vars["f"].get()
            x0 = float(self.msd_vars["x0"].get())
            v0 = float(self.msd_vars["v0"].get())
            cfg = build_mass_spring_damper(m, c, k, f_expr, x0, v0, t_end, h)
            equations = cfg["equations"]
            self.state_names = cfg["state_names"]
            self.state_units = cfg["state_units"]
            y0 = cfg["y0"]
            self.analytical_fn = None
            desc = f"[Engineering Model] {cfg['description']}  |  x' = v,  v' = [F(t) - cv - kx]/m"

        elif mode == "Series RLC Circuit":
            r_v = float(self.rlc_vars["r"].get())
            l_v = float(self.rlc_vars["l"].get())
            c_v = float(self.rlc_vars["c"].get())
            v_expr = self.rlc_vars["v"].get()
            q0 = float(self.rlc_vars["q0"].get())
            i0 = float(self.rlc_vars["i0"].get())
            cfg = build_rlc_circuit(r_v, l_v, c_v, v_expr, q0, i0, t_end, h)
            equations = cfg["equations"]
            self.state_names = cfg["state_names"]
            self.state_units = cfg["state_units"]
            y0 = cfg["y0"]
            self.analytical_fn = None
            desc = f"[Engineering Model] {cfg['description']}  |  q' = i,  i' = [V(t) - Ri - q/C]/L"

        else:  # Custom ODE / System
            d = int(self.custom_dim_var.get())
            equations = [v.get() for v in self.custom_eq_vars]
            y0 = [float(v.get()) for v in self.custom_y0_vars]
            self.state_names = [f"y[{i}]" if d > 1 else "y" for i in range(d)]
            self.state_units = [""] * d
            ref_list = [v.get() for v in self.custom_ref_vars]
            if all(r.strip() for r in ref_list):
                self.analytical_fn = compile_analytical_expr(ref_list)
            else:
                self.analytical_fn = None
            desc = f"[Custom {d}D System] Equations: " + " ; ".join(
                f"d({self.state_names[i]})/dt = {equations[i]}" for i in range(d)
            )

        methods = []
        if self.use_euler.get():
            methods.append("Euler")
        if self.use_heun.get():
            methods.append("Heun")
        if self.use_rk4.get():
            methods.append("RK4")
        if not methods:
            raise ValueError("Please select at least one numerical method.")

        return equations, y0, (t0, t_end), h, methods, desc

    def run_simulation(self):
        try:
            equations, y0, t_span, h, methods, desc = self._gather_problem_config()
            self.rhs_fn, self.dim = compile_rhs(equations)
            self.y0_curr = y0
            self.t_span_curr = t_span
            self.h_curr = h
            self.methods_curr = methods

            self.results = {}
            warnings = []
            for m in methods:
                res = solve_ode(self.rhs_fn, t_span, y0, h, method=m)
                self.results[m] = res
                if res["warning"]:
                    warnings.append(f"{m}: {res['warning']}")

            # Dense reference grid for smooth plotting
            n_dense = 400
            self.t_dense = [t_span[0] + (t_span[1] - t_span[0]) * i / (n_dense - 1) for i in range(n_dense)]
            try:
                self.ref_dense, self.ref_source = compute_reference(self.rhs_fn, self.t_dense, y0, self.analytical_fn)
            except Exception:
                self.ref_dense, self.ref_source = None, "Unavailable"

            banner = desc
            if warnings:
                banner += "\nWARNING: " + " | ".join(warnings)
            self.info_var.set(banner)

            # Update dropdowns
            state_opts = [f"{i}: {self.state_names[i]}" for i in range(self.dim)]
            self.cb_plot_state["values"] = state_opts
            self.plot_state_var.set(state_opts[0])

            self.cb_insp_method["values"] = methods
            if self.insp_method_var.get() not in methods:
                self.insp_method_var.set(methods[0])

            self._refresh_solution_plot()
            self._refresh_phase_plot()
            self._configure_stage_slider()
            self._populate_initial_error_table()
            self.update_stability()

        except Exception as exc:
            messagebox.showerror("Input / Solver Error", str(exc))

    def _refresh_solution_plot(self):
        if not self.results:
            return
        idx = int(self.plot_state_var.get().split(":")[0])
        series = []
        if self.ref_dense is not None:
            series.append({
                "x": self.t_dense,
                "y": [row[idx] for row in self.ref_dense],
                "label": f"Reference ({self.ref_source})",
                "color": COLORS["Reference"],
                "dashed": True,
                "markers": False,
            })
        for m, res in self.results.items():
            series.append({
                "x": res["t"],
                "y": [row[idx] for row in res["y"]],
                "label": f"{m} (steps={res['steps']})",
                "color": COLORS[m],
                "dashed": False,
                "markers": True,
            })
        unit = f" [{self.state_units[idx]}]" if self.state_units[idx] else ""
        self.plot_sol_widget.plot_series(
            series,
            title=f"Numerical Solution vs. Time — {self.state_names[idx]}",
            xlabel="Time t",
            ylabel=f"{self.state_names[idx]}{unit}",
        )

    def _refresh_phase_plot(self):
        if self.dim != 2 or not self.results:
            self.phase_note.config(text="Phase-plane portrait requires a 2D coupled system (e.g., Harmonic Oscillator, Mass-Spring-Damper, RLC).")
            self.plot_phase_widget.plot_series([], "Phase Portrait (2D Systems Only)", "State 0", "State 1")
            return

        self.phase_note.config(text=f"Phase-Plane Trajectory: {self.state_names[0]} vs. {self.state_names[1]}")
        series = []
        if self.ref_dense is not None:
            series.append({
                "x": [row[0] for row in self.ref_dense],
                "y": [row[1] for row in self.ref_dense],
                "label": f"Reference ({self.ref_source})",
                "color": COLORS["Reference"],
                "dashed": True,
            })
        for m, res in self.results.items():
            series.append({
                "x": [row[0] for row in res["y"]],
                "y": [row[1] for row in res["y"]],
                "label": m,
                "color": COLORS[m],
                "markers": True,
            })
        self.plot_phase_widget.plot_series(
            series,
            title="Phase-Plane Trajectory",
            xlabel=self.state_names[0],
            ylabel=self.state_names[1],
        )

    def _configure_stage_slider(self):
        m = self.insp_method_var.get()
        if m not in self.results:
            return
        max_step = max(0, self.results[m]["steps"] - 1)
        self.step_scale.config(from_=0, to=max_step)
        self.step_scale.set(0)
        self._update_stage_inspector()

    def _update_stage_inspector(self):
        m = self.insp_method_var.get()
        if m not in self.results:
            return
        res = self.results[m]
        self.stage_text.delete("1.0", tk.END)
        if res["steps"] == 0:
            self.stage_text.insert(tk.END, "No steps completed (solver halted at t0 due to singularity/overflow).")
            return

        n = min(int(self.step_scale.get()), res["steps"] - 1)
        t_n = res["t"][n]
        t_next = res["t"][n + 1]
        h_n = res["h_actual"][n]
        y_n = res["y"][n]
        y_next = res["y"][n + 1]
        stages = res["stages"][n]

        lines = [
            f"METHOD: {m}   |   STEP INDEX: n = {n} of {res['steps'] - 1}",
            f"INTERVAL: t_n = {t_n:.6f}  -->  t_{{n+1}} = {t_next:.6f}   (Actual Step h_n = {h_n:.6f})",
            f"TOTAL RHS EVALUATIONS: {res['rhs_evals']}   |   EXECUTION TIME: {res['exec_time_ms']:.4f} ms",
            "-" * 78,
            f"Start State y_n      : {[round(v, 8) for v in y_n]}",
        ]
        for k_name, k_val in stages.items():
            lines.append(f"Intermediate Slope {k_name}: {[round(v, 8) for v in k_val]}")
        lines.append("-" * 78)
        lines.append(f"Updated State y_{{n+1}}: {[round(v, 8) for v in y_next]}")
        self.stage_text.insert(tk.END, "\n".join(lines))

    def _populate_initial_error_table(self):
        for row in self.err_tree.get_children():
            self.err_tree.delete(row)
        self.ref_mode_lbl.config(text=f"Reference Source: {self.ref_source}")

        if self.ref_dense is None:
            return

        for m, res in self.results.items():
            y_ref_grid, _ = compute_reference(self.rhs_fn, res["t"], self.y0_curr, self.analytical_fn)
            metrics = compute_error_metrics(res["y"], y_ref_grid)
            self.err_tree.insert("", tk.END, values=(
                m,
                f"{res['h_nominal']:.5g}",
                res["steps"],
                res["rhs_evals"],
                f"{metrics['max_error']:.4e}",
                f"{metrics['rmse']:.4e}",
                "—",
                f"{res['exec_time_ms']:.3f}",
            ))

    def run_refinement(self):
        if not self.results:
            return
        for row in self.err_tree.get_children():
            self.err_tree.delete(row)

        h_levels = [self.h_curr / (2 ** k) for k in range(4)]
        conv_series = []

        for m in self.methods_curr:
            prev_err = None
            valid_h, valid_e = [], []

            for h_sub in h_levels:
                try:
                    sub = solve_ode(self.rhs_fn, self.t_span_curr, self.y0_curr, h_sub, method=m)
                    if sub["warning"]:
                        self.err_tree.insert("", tk.END, values=(
                            m, f"{h_sub:.5g}", sub["steps"], sub["rhs_evals"], "Unstable", "—", "—", f"{sub['exec_time_ms']:.3f}"
                        ))
                        prev_err = None
                        continue

                    y_ref_sub, _ = compute_reference(self.rhs_fn, sub["t"], self.y0_curr, self.analytical_fn)
                    met = compute_error_metrics(sub["y"], y_ref_sub)
                    err = met["max_error"]
                    order_str = f"{math.log2(prev_err / err):.3f}" if (prev_err and err > 1e-15 and prev_err > 1e-15) else "—"

                    self.err_tree.insert("", tk.END, values=(
                        m, f"{h_sub:.5g}", sub["steps"], sub["rhs_evals"],
                        f"{err:.4e}", f"{met['rmse']:.4e}", order_str, f"{sub['exec_time_ms']:.3f}"
                    ))
                    prev_err = err
                    if err > 0:
                        valid_h.append(h_sub)
                        valid_e.append(err)
                except ValueError:
                    break

            if len(valid_h) >= 2:
                conv_series.append({"x": valid_h, "y": valid_e, "label": m, "color": COLORS[m], "markers": True})

        self.plot_conv_widget.plot_series(
            conv_series,
            title="Log-Log Convergence Plot (Max Error vs. Step Size h)",
            xlabel="Step Size h (log10)",
            ylabel="Max Global Error (log10)",
            log_x=True,
            log_y=True,
        )

    def update_stability(self):
        try:
            lam = float(self.lam_var.get())
            h_s = float(self.stab_h_var.get())
            z = complex(h_s * lam, 0.0)
            amps = amplification_factors(z)

            lines = [f"Test Equation: y' = λy   |   z = h·λ = ({h_s})·({lam}) = {z.real:.4f}"]
            for m in ["Euler", "Heun", "RK4"]:
                r_val = amps[m]
                status = "STABLE (|R(z)| <= 1)" if r_val <= 1.0 else "UNSTABLE (|R(z)| > 1, diverges)"
                lines.append(f"  • {m:<6}: |R(z)| = {r_val:.4f}  -->  {status}")
            self.stab_status_lbl.config(text="\n".join(lines))
            self.plot_stab_widget.plot_stability(z)
        except ValueError as exc:
            messagebox.showerror("Stability Input Error", str(exc))

    def export_csv(self):
        if not self.results:
            return
        m = self.insp_method_var.get()
        res = self.results[m]
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=f"ode_{m.lower()}_h{self.h_curr}.csv",
            filetypes=[("CSV Files", "*.csv")],
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t"] + self.state_names)
            for ti, yi in zip(res["t"], res["y"]):
                writer.writerow([ti] + yi)
        messagebox.showinfo("Export Complete", f"Saved {m} numerical table to:\n{path}")


if __name__ == "__main__":
    app = ODESolverApp()
    app.mainloop()