import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
from scipy.stats import qmc
from scipy.optimize import minimize
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import json

# Precomputed quadrature grids for fast, alias-free resistance evaluation
_S_G, _U_G = np.meshgrid((np.arange(16) + 0.5) / 16.0, (np.arange(16) + 0.5) / 16.0, indexing='ij')
_N_THETA = 400
_THETA_MAX = 0.5 * np.pi * 0.998
_DTHETA = _THETA_MAX / _N_THETA
_THETA = (np.arange(_N_THETA) + 0.5) * _DTHETA
_SIN_T = np.sin(_THETA)
_SIN2_T = _SIN_T**2
_SEC_T = 1.0 / np.cos(_THETA)
_SEC2_T = _SEC_T**2
_SEC3_T = _SEC_T**3

# --- Hydrodynamic & Optimization Functions ---
def calculate_resistance(L, B, T, Cp, V, spacing=0.45, use_transition=False):
    if V <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 1.0

    rho, nu, g = 998.0, 1.004e-6, 9.81
    Cb = (2.0 / 3.0) * Cp
    a_poly = 7.5 * Cp - 5.0  # Smooth quartic coefficient for exact Cp in [0.533, 0.80]

    # Exact Static Wetted Surface Area (S) of Y(x,z) = (B/2)*(1-s^2)*(1+a*s^2)*(1-u^2)
    f_s = (1.0 - _S_G**2) * (1.0 + a_poly * _S_G**2)
    df_ds = 2.0 * _S_G * (a_poly - 1.0 - 2.0 * a_poly * _S_G**2)
    dydx = (B / L) * df_ds * (1.0 - _U_G**2)
    dydz = (B / T) * _U_G * f_s
    S_static = 2.0 * L * T * np.mean(np.sqrt(1.0 + dydx**2 + dydz**2))

    # Dynamic Sinkage Approximation (slender displacement hull, deep water)
    Fn = V / np.sqrt(g * L)
    dz = L * 0.055 * Cb * (Fn**2) / (1.0 + 1.8 * (Fn**4))
    S_eff = S_static + 2.0 * L * dz
    T_eff = T + dz

    # Skin Friction (ITTC-1957 with optional Prandtl-Schlichting laminar transition)
    Re = (V * L) / nu
    Re_crit = 3.5e5
    if Re <= 1e3 or (use_transition and Re <= Re_crit):
        Cf = 1.328 / np.sqrt(Re)
    else:
        Cf_turb = 0.075 / (np.log10(Re) - 2.0)**2
        if use_transition:
            Cf_turb_c = 0.075 / (np.log10(Re_crit) - 2.0)**2
            Cf_lam_c = 1.328 / np.sqrt(Re_crit)
            Cf = Cf_turb - (Re_crit / Re) * (Cf_turb_c - Cf_lam_c)
        else:
            Cf = Cf_turb

    # Holtrop-Mennen 3D Form Factor (1 + k1) + Molland Catamaran Viscous Interference
    vol = L * B * T * Cb
    L_R = L * (1.0 - Cp)  # Fore-aft symmetric hull (lcb = 0)
    one_plus_k1 = (
        0.93
        + 0.487118
        * ((B / L)**1.06806)
        * ((T / L)**0.46106)
        * ((L / L_R)**0.121563)
        * (((L**3) / vol)**0.36486)
        * ((1.0 - Cp)**(-0.604247))
    )
    k1 = max(0.0, one_plus_k1 - 1.0)
    if spacing > 0.0:
        eff_spacing = max(spacing, B * 1.1)
        k_eff = k1 * (1.0 + 0.5 * (B / eff_spacing))
    else:
        eff_spacing = 0.0
        k_eff = k1

    form_factor = 1.0 + k_eff
    Rv = 0.5 * rho * (V**2) * S_eff * Cf * form_factor

    # Wave-Making Resistance (Rw) via Closed-Form Michell Integral + Stern BL Damping
    k0 = g / (V**2)

    # Vertical integral: int_{-T_eff}^0 (1 - (z/T_eff)^2) * exp(k0 * z * sec^2(theta)) dz
    az = k0 * T_eff * _SEC2_T
    az_safe = np.maximum(az, 0.05)
    Iz = T_eff * np.where(
        az < 0.05,
        2.0/3.0 - az/4.0 + (az**2)/15.0 - (az**3)/72.0,
        (az_safe**2 - 2.0 + 2.0 * (az_safe + 1.0) * np.exp(-az_safe)) / (az_safe**3)
    )

    # Exact longitudinal integrals for f(s) = (1-s^2)*(1+a*s^2)
    b = 0.5 * k0 * L * _SEC_T
    b_safe = np.maximum(b, 0.5)
    sin_b = np.sin(b_safe)
    cos_b = np.cos(b_safe)

    # I_b = int_0^1 f(s) * cos(b*s) ds
    I_b = np.where(
        b < 0.5,
        (2.0/3.0 + 2.0*a_poly/15.0)
        - (b**2 / 2.0) * (2.0/15.0 + 2.0*a_poly/35.0)
        + (b**4 / 24.0) * (2.0/35.0 + 2.0*a_poly/63.0)
        - (b**6 / 720.0) * (2.0/63.0 + 2.0*a_poly/99.0),
        (
            ((2.0 + 10.0*a_poly) * (b_safe**2) - 24.0*a_poly) * sin_b
            + (-2.0*(1.0 + a_poly) * (b_safe**3) + 24.0*a_poly*b_safe) * cos_b
        ) / (b_safe**5)
    )

    # K_b = int_0^1 f'(s) * cos(b*s) ds  (needed for stern boundary-layer damping)
    K_b = np.where(
        b < 0.5,
        -1.0
        + (b**2) * (0.25 + a_poly/12.0)
        - (b**4) * (1.0/72.0 + a_poly/144.0)
        + (b**6) * (1.0/2880.0 + a_poly/4800.0),
        (
            ((2.0 - 2.0*a_poly) * (b_safe**2) - 24.0*a_poly)
            + (-(2.0 + 10.0*a_poly) * (b_safe**2) + 24.0*a_poly) * cos_b
            + (-2.0*(1.0 + a_poly) * (b_safe**3) + 24.0*a_poly*b_safe) * sin_b
        ) / (b_safe**4)
    )

    # Boundary-layer displacement thickness at stern damps stern wave relative to bow wave
    delta_star = (0.04625 * L * (Re**(-0.2))) if Re > 1e3 else (1.72 * L / np.sqrt(Re))
    beta_s = float(np.clip(1.0 - 2.0 * delta_star / B, 0.70, 1.0))

    P_term = (1.0 - beta_s) * 0.5 * B * Iz * K_b
    Q_term = (1.0 + beta_s) * 0.5 * B * Iz * (-b * I_b)
    spec = (P_term**2 + Q_term**2) * _SEC3_T
    pref = 4.0 * rho * (g**2) / (np.pi * (V**2))

    Rw_iso = pref * np.sum(spec) * _DTHETA

    # Tuck-Michell Catamaran Wave Interference (per demihull) with Filon anti-aliasing
    if eff_spacing > 0.0:
        phi = k0 * eff_spacing * _SEC2_T * _SIN_T
        dphi = k0 * eff_spacing * _SEC3_T * (1.0 + _SIN2_T) * _DTHETA
        interf_kernel = np.cos(phi) * np.sinc(dphi / (2.0 * np.pi))
        Rint = pref * np.sum(spec * interf_kernel) * _DTHETA
    else:
        Rint = 0.0

    Rw = max(0.0, Rw_iso + Rint)
    Rt = Rv + Rw
    return Rt, Rv, Rw, Rint, form_factor

def run_monte_carlo(target_disp_kg, disp_tolerance, n_samples=10000, V=1.0, fixed_L=None, spacing=0.45, use_transition=False):
    if target_disp_kg <= 0.0 or (fixed_L is not None and fixed_L <= 0.0):
        return None

    vol_target = target_disp_kg / 998.0
    D0 = vol_target ** (1.0 / 3.0)

    # Scale-free sampling bounds (no artificial upper limit on boat size)
    L_min = 2.0 * D0
    L_max = max(25.0 * D0, 2.5 * (V**2) / 9.81)
    BT_min, BT_max = 0.5, 6.0
    Cp_min, Cp_max = 0.55, 0.75

    # Sample (L, B/T, Cp) via LHS and solve B, T analytically so zero candidates are discarded
    if fixed_L is not None:
        sampler = qmc.LatinHypercube(d=2)
        u = sampler.random(n=n_samples)
        L_v = np.full(n_samples, float(fixed_L))
        BT_v = np.exp(np.log(BT_min) + u[:, 0] * (np.log(BT_max) - np.log(BT_min)))
        Cp_v = Cp_min + u[:, 1] * (Cp_max - Cp_min)
    else:
        sampler = qmc.LatinHypercube(d=3)
        u = sampler.random(n=n_samples)
        L_v = np.exp(np.log(L_min) + u[:, 0] * (np.log(L_max) - np.log(L_min)))
        BT_v = np.exp(np.log(BT_min) + u[:, 1] * (np.log(BT_max) - np.log(BT_min)))
        Cp_v = Cp_min + u[:, 2] * (Cp_max - Cp_min)

    T_v = np.sqrt(vol_target / (L_v * BT_v * Cp_v * (2.0 / 3.0)))
    B_v = BT_v * T_v

    Rt_v = np.array([
        calculate_resistance(L, B, T, Cp, V, spacing, use_transition)[0]
        for L, B, T, Cp in zip(L_v, B_v, T_v, Cp_v)
    ])

    best_lhs = int(np.argmin(Rt_v))
    Rt0, Rv0, Rw0, Rint0, ff0 = calculate_resistance(
        L_v[best_lhs], B_v[best_lhs], T_v[best_lhs], Cp_v[best_lhs], V, spacing, use_transition
    )
    best = {
        'L': float(L_v[best_lhs]),
        'B': float(B_v[best_lhs]),
        'T': float(T_v[best_lhs]),
        'Cp': float(Cp_v[best_lhs]),
        'Rt': float(Rt0),
        'Rv': float(Rv0),
        'Rw': float(Rw0),
        'Rint': float(Rint0),
        '1+k': float(ff0),
        'Disp': float((L_v[best_lhs] * B_v[best_lhs] * T_v[best_lhs] * (Cp_v[best_lhs] * (2.0 / 3.0))) * 998.0),
    }
    min_Rt = best['Rt']

    # Multi-start seeds across 15 length bins so every wave/interference hollow is polished
    if fixed_L is not None:
        seed_indices = [best_lhs]
    else:
        bins = np.geomspace(L_min, L_max, 16)
        seed_indices = []
        for i in range(len(bins) - 1):
            in_bin = np.where((L_v >= bins[i]) & (L_v <= bins[i + 1]))[0]
            if len(in_bin) > 0:
                seed_indices.append(int(in_bin[np.argmin(Rt_v[in_bin])]))
        if best_lhs not in seed_indices:
            seed_indices.append(best_lhs)

    def obj(x):
        L_c = float(fixed_L) if fixed_L is not None else x[0]
        BT_c, Cp_c = (x[0], x[1]) if fixed_L is not None else (x[1], x[2])
        L_cl = L_c if fixed_L is not None else max(L_c, 1e-4)
        BT_cl = np.clip(BT_c, BT_min, BT_max)
        Cp_cl = np.clip(Cp_c, Cp_min, Cp_max)
        T_cl = np.sqrt(vol_target / (L_cl * BT_cl * Cp_cl * (2.0 / 3.0)))
        B_cl = BT_cl * T_cl
        Rt_cl = calculate_resistance(L_cl, B_cl, T_cl, Cp_cl, V, spacing, use_transition)[0]
        pen = (
            ((L_c - L_cl) / max(L_cl, 1e-4))**2
            + (BT_c - BT_cl)**2
            + (Cp_c - Cp_cl)**2
        )
        return Rt_cl + max(1.0, Rt_cl) * 1e5 * pen

    for idx in seed_indices:
        x0 = [BT_v[idx], Cp_v[idx]] if fixed_L is not None else [L_v[idx], BT_v[idx], Cp_v[idx]]
        res = minimize(obj, x0, method='Nelder-Mead', options={'xatol': 1e-5, 'fatol': 1e-6, 'maxiter': 800})
        L_f = float(fixed_L) if fixed_L is not None else float(max(res.x[0], 1e-4))
        BT_f = float(np.clip(res.x[0] if fixed_L is not None else res.x[1], BT_min, BT_max))
        Cp_f = float(np.clip(res.x[1] if fixed_L is not None else res.x[2], Cp_min, Cp_max))
        T_f = float(np.sqrt(vol_target / (L_f * BT_f * Cp_f * (2.0 / 3.0))))
        B_f = float(BT_f * T_f)
        Rt_f, Rv_f, Rw_f, Rint_f, ff_f = calculate_resistance(L_f, B_f, T_f, Cp_f, V, spacing, use_transition)
        if Rt_f < min_Rt:
            min_Rt = Rt_f
            disp_f = (L_f * B_f * T_f * (Cp_f * (2.0 / 3.0))) * 998.0
            best = {
                'L': L_f, 'B': B_f, 'T': T_f, 'Cp': Cp_f,
                'Rt': float(Rt_f), 'Rv': float(Rv_f), 'Rw': float(Rw_f),
                'Rint': float(Rint_f), '1+k': float(ff_f), 'Disp': float(disp_f),
            }

    return best

# --- GUI Application ---
class USVOptimizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("USV Hull Optimizer - Engineering Suite")
        self.root.geometry("1200x840")
        
        self.best_design = None
        self.best_custom_design = None
        self.last_spacing = 0.45
        self.last_transition = False
        self.setup_ui()

    def setup_ui(self):
        sidebar = ttk.Frame(self.root, padding="10")
        sidebar.pack(side="left", fill="y")
        
        ttk.Label(sidebar, text="--- Parameters ---", font=("Arial", 10, "bold")).pack(pady=(0,5))
        
        ttk.Label(sidebar, text="Target Displ. / Hull (kg):").pack()
        self.disp_var = tk.DoubleVar(value=2.5)
        ttk.Entry(sidebar, textvariable=self.disp_var).pack(pady=2)
        
        ttk.Label(sidebar, text="Speed (m/s):").pack()
        self.speed_var = tk.DoubleVar(value=1.0)
        ttk.Entry(sidebar, textvariable=self.speed_var).pack(pady=2)

        ttk.Label(sidebar, text="Catamaran Spacing (m, 0=mono):").pack()
        self.spacing_var = tk.DoubleVar(value=0.45)
        ttk.Entry(sidebar, textvariable=self.spacing_var).pack(pady=2)
        
        self.custom_l_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(sidebar, text="Custom Lwl?", variable=self.custom_l_var, command=self.toggle_custom_l).pack(pady=(4,0))
        self.custom_l_entry_var = tk.DoubleVar(value=1.0)
        self.custom_l_entry = ttk.Entry(sidebar, textvariable=self.custom_l_entry_var, state="disabled")
        self.custom_l_entry.pack(pady=2)

        ttk.Button(sidebar, text="Run Optimization", command=self.optimize).pack(pady=8)
        self.result_text = tk.Text(sidebar, height=12, width=35)
        self.result_text.pack(pady=4)
        
        ttk.Label(sidebar, text="--- Export ---", font=("Arial", 10, "bold")).pack(pady=(8,2))
        self.export_format_var = tk.StringVar(value="CAD Cross-Sections (.txt)")
        self.export_combo = ttk.Combobox(sidebar, textvariable=self.export_format_var, state="readonly")
        self.export_combo['values'] = ("CAD Cross-Sections (.txt)", "Standard Data (.csv)")
        self.export_combo.pack(pady=2)
        ttk.Button(sidebar, text="Export Curves", command=self.export_data).pack(pady=4)
        
        ttk.Label(sidebar, text="--- Analysis ---", font=("Arial", 10, "bold")).pack(pady=(10,4))
        self.max_speed_var = tk.DoubleVar(value=3.0)
        ttk.Entry(sidebar, textvariable=self.max_speed_var, width=10).pack(pady=2)
        ttk.Button(sidebar, text="Resistance Breakdown", command=self.plot_graph).pack(pady=2)
        self.compare_btn = ttk.Button(sidebar, text="Compare Efficiencies", command=self.compare_efficiencies, state="disabled")
        self.compare_btn.pack(pady=4)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side="right", fill="both", expand=True, padx=5, pady=5)
        
        self.plot_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.plot_frame, text=" 3D Hull View ")
        self.setup_3d_canvas()
        
        self.guide_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.guide_frame, text=" SolidWorks Guide ")
        self.setup_guide_tab()

    def setup_3d_canvas(self):
        self.figure = plt.Figure(figsize=(8, 6), dpi=100)
        self.ax = self.figure.add_subplot(111, projection='3d')
        self.ax.mouse_init(pan_btn=None) # Disable middle-mouse pan
        self.canvas = FigureCanvasTkAgg(self.figure, self.plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def setup_guide_tab(self):
        guide_text = tk.Text(self.guide_frame, wrap="word", padx=20, pady=20, font=("Segoe UI", 10))
        guide_text.pack(fill="both", expand=True)
        instructions = (
            "SOLIDWORKS WORKFLOW\n====================\n\n"
            "1. IMPORT: Insert > Curve > Curve Through XYZ Points. Load 4 files (Keel to Deck).\n"
            "2. SKIN: Surfaces tab > Lofted Surface. Select 4 curves in order.\n"
            "3. SEAL: Use Planar Surface to cap the Top (Deck) and the Centerline wall.\n"
            "4. SOLID: Insert > Surface > Knit Surface. Select all 3 skins. CHECK 'Create Solid'.\n"
            "5. MIRROR: Mirror the solid body over the centerline face (Merge Solids: ON).\n"
            "6. HOLLOW: Use the Shell tool on the Top Face to set your wall thickness."
        )
        guide_text.insert("1.0", instructions)
        guide_text.config(state="disabled")

    def toggle_custom_l(self):
        self.custom_l_entry.config(state="normal" if self.custom_l_var.get() else "disabled")

    def optimize(self):
        self.result_text.delete(1.0, tk.END)
        target_disp = self.disp_var.get()
        speed = self.speed_var.get()
        spacing = max(0.0, self.spacing_var.get())
        use_transition = False

        self.last_spacing = spacing
        self.last_transition = use_transition
        
        self.best_design = run_monte_carlo(
            target_disp, 0.01, 10000, speed, spacing=spacing, use_transition=use_transition
        )
        
        if self.custom_l_var.get():
            self.best_custom_design = run_monte_carlo(
                target_disp, 0.01, 10000, speed,
                fixed_L=self.custom_l_entry_var.get(),
                spacing=spacing, use_transition=use_transition
            )
            active_design = self.best_custom_design
            self.compare_btn.config(state="normal" if (self.best_design and self.best_custom_design) else "disabled")
            self.result_text.insert(tk.END, "CUSTOM LENGTH HULL (per hull):\n")
        else:
            self.best_custom_design = None
            active_design = self.best_design
            self.compare_btn.config(state="disabled")
            self.result_text.insert(tk.END, "GLOBAL OPTIMAL HULL (per hull):\n")

        if active_design:
            for k, v in active_design.items():
                self.result_text.insert(tk.END, f"{k}: {v:.4f}\n")
            self.redraw_hull(active_design)
            self.notebook.select(0)
        else:
            messagebox.showwarning(
                "No Valid Hull",
                "Displacement and length must be greater than zero."
            )

    def redraw_hull(self, design):
        L, B, T, Cp = design['L'], design['B'], design['T'], design['Cp']
        a_poly = 7.5 * Cp - 5.0
        self.ax.clear()
        x = np.linspace(-L/2, L/2, 41)
        z = np.linspace(-T, 0, 15)
        X, Z = np.meshgrid(x, z)
        S_x = 2.0 * X / L
        Y = (B / 2.0) * (1.0 - S_x**2) * (1.0 + a_poly * S_x**2) * (1.0 - (Z / T)**2)
        self.ax.plot_surface(X, Y, Z, color='#A0A0A0', shade=True)
        self.ax.plot_surface(X, -Y, Z, color='#A0A0A0', shade=True)
        self.ax.set_box_aspect((L, B*2, T*2))
        self.canvas.draw()

    def plot_graph(self):
        design = self.best_custom_design if self.custom_l_var.get() else self.best_design
        if not design: return
        speeds = np.linspace(0.1, self.max_speed_var.get(), 80)
        
        rt_list, rv_list, rw_list, rint_list = [], [], [], []
        for v in speeds:
            rt, rv, rw, rint, _ = calculate_resistance(
                design['L'], design['B'], design['T'], design['Cp'], v,
                spacing=self.last_spacing, use_transition=self.last_transition
            )
            rt_list.append(rt)
            rv_list.append(rv)
            rw_list.append(rw)
            rint_list.append(rint)
            
        win = tk.Toplevel(self.root)
        win.title("Resistance Breakdown (Per Demihull)")
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        
        ax.plot(speeds, rv_list, 'g-', label="Viscous (Friction + Form Rv)")
        ax.plot(speeds, rw_list, 'b-', label="Total Wave (Rw = Rw_iso + Rint)")
        if self.last_spacing > 0.0:
            ax.plot(speeds, rint_list, 'c:', linewidth=1.5, label=f"Catamaran Wave Interf. (s={self.last_spacing:.2f}m)")
        ax.plot(speeds, rt_list, 'r--', linewidth=2, label="Total Resistance (Rt)")
        
        ax.set_xlabel("Speed (m/s)")
        ax.set_ylabel("Resistance per Hull (N)")
        mode = f"Catamaran s={self.last_spacing:.2f}m" if self.last_spacing > 0.0 else "Isolated Monohull"
        ax.set_title(f"Resistance Components (L={design['L']:.3f}m, {mode})")
        ax.legend()
        ax.grid(True, linestyle=':')
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)

    def compare_efficiencies(self):
        if not self.best_design or not self.best_custom_design: return
        v_range = np.linspace(0.1, self.max_speed_var.get(), 80)
        rt_opt = [
            calculate_resistance(
                self.best_design['L'], self.best_design['B'], self.best_design['T'], self.best_design['Cp'], v,
                spacing=self.last_spacing, use_transition=self.last_transition
            )[0] for v in v_range
        ]
        rt_cust = [
            calculate_resistance(
                self.best_custom_design['L'], self.best_custom_design['B'], self.best_custom_design['T'], self.best_custom_design['Cp'], v,
                spacing=self.last_spacing, use_transition=self.last_transition
            )[0] for v in v_range
        ]
        
        win = tk.Toplevel(self.root)
        win.title("Global vs Custom Efficiency (Per Demihull)")
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(v_range, rt_opt, 'g-', label=f"Global Opt (L={self.best_design['L']:.3f}m)")
        ax.plot(v_range, rt_cust, 'r--', label=f"Custom (L={self.best_custom_design['L']:.3f}m)")
        ax.set_xlabel("Speed (m/s)"); ax.set_ylabel("Total Resistance per Hull (N)"); ax.legend(); ax.grid(True)
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack()
        
        penalty = ((self.best_custom_design['Rt'] - self.best_design['Rt']) / self.best_design['Rt']) * 100.0
        if penalty < -0.01:
            msg = f"Efficiency Gain: {-penalty:.2f}% less drag than global bounds (L={self.best_design['L']:.3f}m)."
        else:
            msg = f"Efficiency Penalty: {max(0.0, penalty):.2f}% additional drag at cruise."
        ttk.Label(win, text=msg, font=("Arial", 10, "bold")).pack(pady=10)

    def export_data(self):
        design = self.best_custom_design if self.custom_l_var.get() else self.best_design
        if not design: return
        if self.export_format_var.get() == "CAD Cross-Sections (.txt)":
            L, B, T, Cp = design['L'], design['B'], design['T'], design['Cp']
            a_poly = 7.5 * Cp - 5.0
            fp = filedialog.asksaveasfilename(initialfile="Hull_Curve")
            if not fp: return
            z_slices = [-T, -T * 0.66, -T * 0.33, 0]
            names = ["1_Keel", "2_Lower", "3_Upper", "4_Deck"]
            for z, name in zip(z_slices, names):
                pts = [
                    f"{x*1000:.4f} {(B/2.0)*(1.0 - (2.0*x/L)**2)*(1.0 + a_poly*(2.0*x/L)**2)*(1.0 - (z/T)**2)*1000:.4f} {z*1000:.4f}"
                    for x in np.linspace(-L/2.0, L/2.0, 50)
                ]
                with open(f"{fp}_{name}.txt", "w") as f: f.write("\n".join(pts))
            messagebox.showinfo("Success", "Curves exported for SolidWorks!")
        else:
            fp = filedialog.asksaveasfilename(defaultextension=".csv")
            if fp: pd.DataFrame([design]).to_csv(fp, index=False)

if __name__ == "__main__":
    root = tk.Tk(); app = USVOptimizerApp(root); root.mainloop()