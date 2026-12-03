import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
from scipy.stats import qmc
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import json

# --- Hydrodynamic & Optimization Functions ---
def calculate_resistance(L, B, T, Cp, V):
    rho, nu, g = 998.0, 1.004e-6, 9.81
    
    # Surface Area Approximation
    S = L * (B + 2*T) * np.sqrt(Cp) 
    
    # Viscous / Surface Friction Resistance (Rv)
    Re = (V * L) / nu
    Cf = 0.075 / (np.log10(Re) - 2)**2 if Re > 0 else 0
    Rv = 0.5 * rho * V**2 * S * Cf
    
    # Wave-Making Resistance (Rw)
    Fn = V / np.sqrt(g * L) if V > 0 else 0
    Cw = 0.01 * (B/L)**2 * np.exp(-0.1/Fn**2) if Fn > 0 else 0
    Rw = 0.5 * rho * V**2 * S * Cw
    
    Rint = Rw * 0.15 # Appendage/Interference factor
    Rt = Rv + Rw + Rint
    return Rt, Rv, Rw

def run_monte_carlo(target_disp_kg, disp_tolerance, n_samples=10000, V=1.0, fixed_L=None):
    sampler = qmc.LatinHypercube(d=4)
    sample = sampler.random(n=n_samples)
    l_b = [fixed_L if fixed_L else 0.6, 0.06, 0.03, 0.55]
    u_b = [(fixed_L + 1e-5) if fixed_L else 1.0, 0.12, 0.06, 0.75]
    scaled = qmc.scale(sample, l_b, u_b)
    best = None
    min_Rt = float('inf')
    for row in scaled:
        L, B, T, Cp = row
        disp = (L * B * T * (Cp * 0.9)) * 998.0
        if abs(disp - target_disp_kg) <= (target_disp_kg * disp_tolerance):
            Rt, Rv, Rw = calculate_resistance(L, B, T, Cp, V)
            if Rt < min_Rt:
                min_Rt = Rt
                best = {'L': L, 'B': B, 'T': T, 'Cp': Cp, 'Rt': Rt, 'Disp': disp}
    return best

# --- GUI Application ---
class USVOptimizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("USV Hull Optimizer - Engineering Suite")
        self.root.geometry("1200x820")
        
        self.best_design = None
        self.best_custom_design = None
        self.setup_ui()

    def setup_ui(self):
        sidebar = ttk.Frame(self.root, padding="10")
        sidebar.pack(side="left", fill="y")
        
        ttk.Label(sidebar, text="--- Parameters ---", font=("Arial", 10, "bold")).pack(pady=(0,5))
        
        ttk.Label(sidebar, text="Target Displ. (kg):").pack()
        self.disp_var = tk.DoubleVar(value=2.5)
        ttk.Entry(sidebar, textvariable=self.disp_var).pack(pady=2)
        
        ttk.Label(sidebar, text="Speed (m/s):").pack()
        self.speed_var = tk.DoubleVar(value=1.0)
        ttk.Entry(sidebar, textvariable=self.speed_var).pack(pady=2)
        
        self.custom_l_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(sidebar, text="Custom Lwl?", variable=self.custom_l_var, command=self.toggle_custom_l).pack(pady=(5,0))
        self.custom_l_entry_var = tk.DoubleVar(value=0.8)
        self.custom_l_entry = ttk.Entry(sidebar, textvariable=self.custom_l_entry_var, state="disabled")
        self.custom_l_entry.pack(pady=2)

        ttk.Button(sidebar, text="Run Optimization", command=self.optimize).pack(pady=10)
        self.result_text = tk.Text(sidebar, height=10, width=35)
        self.result_text.pack(pady=5)
        
        ttk.Label(sidebar, text="--- Export ---", font=("Arial", 10, "bold")).pack(pady=(10,2))
        self.export_format_var = tk.StringVar(value="CAD Cross-Sections (.txt)")
        self.export_combo = ttk.Combobox(sidebar, textvariable=self.export_format_var, state="readonly")
        self.export_combo['values'] = ("CAD Cross-Sections (.txt)", "Standard Data (.csv)")
        self.export_combo.pack(pady=2)
        ttk.Button(sidebar, text="Export Curves", command=self.export_data).pack(pady=5)
        
        ttk.Label(sidebar, text="--- Analysis ---", font=("Arial", 10, "bold")).pack(pady=(15,5))
        self.max_speed_var = tk.DoubleVar(value=3.0)
        ttk.Entry(sidebar, textvariable=self.max_speed_var, width=10).pack(pady=2)
        ttk.Button(sidebar, text="Resistance Breakdown", command=self.plot_graph).pack(pady=2)
        self.compare_btn = ttk.Button(sidebar, text="Compare Efficiencies", command=self.compare_efficiencies, state="disabled")
        self.compare_btn.pack(pady=5)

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
        
        self.best_design = run_monte_carlo(target_disp, 0.01, 10000, speed)
        
        if self.custom_l_var.get():
            self.best_custom_design = run_monte_carlo(target_disp, 0.01, 10000, speed, fixed_L=self.custom_l_entry_var.get())
            active_design = self.best_custom_design
            self.compare_btn.config(state="normal")
            self.result_text.insert(tk.END, "CUSTOM LENGTH HULL:\n")
        else:
            self.best_custom_design = None
            active_design = self.best_design
            self.compare_btn.config(state="disabled")
            self.result_text.insert(tk.END, "GLOBAL OPTIMAL HULL:\n")

        if active_design:
            for k, v in active_design.items():
                self.result_text.insert(tk.END, f"{k}: {v:.4f}\n")
            self.redraw_hull(active_design)
            self.notebook.select(0)

    def redraw_hull(self, design):
        L, B, T = design['L'], design['B'], design['T']
        self.ax.clear()
        x = np.linspace(-L/2, L/2, 35)
        z = np.linspace(-T, 0, 15)
        X, Z = np.meshgrid(x, z)
        Y = (B/2) * (1 - (2*X/L)**2) * (1 - (Z/T)**2)
        self.ax.plot_surface(X, Y, Z, color='#A0A0A0', shade=True)
        self.ax.plot_surface(X, -Y, Z, color='#A0A0A0', shade=True)
        self.ax.set_box_aspect((L, B*2, T*2))
        self.canvas.draw()

    def plot_graph(self):
        design = self.best_custom_design if self.custom_l_var.get() else self.best_design
        if not design: return
        speeds = np.linspace(0.1, self.max_speed_var.get(), 50)
        
        rt_list, rv_list, rw_list = [], [], []
        for v in speeds:
            rt, rv, rw = calculate_resistance(design['L'], design['B'], design['T'], design['Cp'], v)
            rt_list.append(rt)
            rv_list.append(rv)
            rw_list.append(rw)
            
        win = tk.Toplevel(self.root)
        win.title("Resistance Breakdown")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        
        ax.plot(speeds, rv_list, 'g-', label="Surface Friction (Viscous Rv)")
        ax.plot(speeds, rw_list, 'b-', label="Wave Resistance (Rw)")
        ax.plot(speeds, rt_list, 'r--', linewidth=2, label="Total Resistance (Rt)")
        
        ax.set_xlabel("Speed (m/s)")
        ax.set_ylabel("Resistance (N)")
        ax.set_title(f"Resistance Components (L={design['L']:.3f}m)")
        ax.legend()
        ax.grid(True, linestyle=':')
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)

    def compare_efficiencies(self):
        if not self.best_design or not self.best_custom_design: return
        v_range = np.linspace(0.1, self.max_speed_var.get(), 50)
        rt_opt = [calculate_resistance(self.best_design['L'], self.best_design['B'], self.best_design['T'], self.best_design['Cp'], v)[0] for v in v_range]
        rt_cust = [calculate_resistance(self.best_custom_design['L'], self.best_custom_design['B'], self.best_custom_design['T'], self.best_custom_design['Cp'], v)[0] for v in v_range]
        
        win = tk.Toplevel(self.root)
        win.title("Global vs Custom Efficiency")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(v_range, rt_opt, 'g-', label=f"Global Opt (L={self.best_design['L']:.3f}m)")
        ax.plot(v_range, rt_cust, 'r--', label=f"Custom (L={self.best_custom_design['L']:.3f}m)")
        ax.set_xlabel("Speed (m/s)"); ax.set_ylabel("Total Resistance (N)"); ax.legend(); ax.grid(True)
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack()
        
        penalty = ((self.best_custom_design['Rt'] - self.best_design['Rt']) / self.best_design['Rt']) * 100
        ttk.Label(win, text=f"Efficiency Penalty: {penalty:.2f}% additional drag at cruise.", font=("Arial", 10, "bold")).pack(pady=10)

    def export_data(self):
        design = self.best_custom_design if self.custom_l_var.get() else self.best_design
        if not design: return
        if self.export_format_var.get() == "CAD Cross-Sections (.txt)":
            L, B, T = design['L'], design['B'], design['T']
            fp = filedialog.asksaveasfilename(initialfile="Hull_Curve")
            if not fp: return
            z_slices = [-T, -T * 0.66, -T * 0.33, 0]
            names = ["1_Keel", "2_Lower", "3_Upper", "4_Deck"]
            for z, name in zip(z_slices, names):
                pts = [f"{x*1000:.4f} {(B/2)*(1-(2*x/L)**2)*(1-(z/T)**2)*1000:.4f} {z*1000:.4f}" for x in np.linspace(-L/2, L/2, 50)]
                with open(f"{fp}_{name}.txt", "w") as f: f.write("\n".join(pts))
            messagebox.showinfo("Success", "Curves exported for SolidWorks!")
        else:
            fp = filedialog.asksaveasfilename(defaultextension=".csv")
            if fp: pd.DataFrame([design]).to_csv(fp, index=False)

if __name__ == "__main__":
    root = tk.Tk(); app = USVOptimizerApp(root); root.mainloop()