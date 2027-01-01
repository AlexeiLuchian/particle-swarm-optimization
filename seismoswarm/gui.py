import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from .date import (SCENARII_HIPOCENTRU, SCENARII_MODEL, genereaza_scenariu_hipocentru,
                   genereaza_scenariu_model)
from .model_viteza import ModelStratificat, TabelTimpi
from .probleme import ProblemaHipocentru, ProblemaModelViteza
from .pso import NUME_TOPOLOGII, PSO, TOPOLOGII, Parametri

PROBLEME = ["1. Localizarea hipocentrului", "2. Determinarea modelului de viteză"]
VARIANTE = {"gbest": ["gbest"],
            "lbest social": ["lbest-social"],
            "lbest geografic": ["lbest-geografic"],
            "Toate 3 (comparație)": list(TOPOLOGII)}
CULORI = {"gbest": "#1f77b4", "lbest-social": "#ff7f0e", "lbest-geografic": "#2ca02c"}
AXE_PROBLEMA_2 = (1, 4)     # la problema 2 se afișează planul (Vp strat 2, grosime strat 2)
PAUZA_MS = 50               # pauza dintre cadrele animației

# (cheie din Parametri, eticheta afișată, valoarea implicită)
CAMPURI_PARAMETRI = [
    ("numar_particule", "Număr particule", 30),
    ("numar_iteratii", "Număr iterații", 150),
    ("w_initial", "w inițial", 0.9),
    ("w_final", "w final (egal cu inițial = w fix)", 0.4),
    ("c1", "c1 (cognitiv)", 2.0),
    ("c2", "c2 (social)", 2.0),
    ("alfa_vmax", "α  (Vmax = α · lățimea domeniului)", 0.1),
    ("dimensiune_vecinatate", "Vecinătate lbest (3 sau 5)", 3),
]
CAMPURI_INTREGI = {"numar_particule", "numar_iteratii", "dimensiune_vecinatate"}


class Aplicatie(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SeismoSwarm – PSO în seismologia zonei Vrancea")
        self.geometry("1350x820")

        self.model = ModelStratificat.referinta()   # modelul de viteză folosit la problema 1
        self.tabel = TabelTimpi(self.model)          # timpii precalculați (~1 s, o singură dată)
        self.problema = None
        self.roiuri = []                             # un obiect PSO pentru fiecare variantă afișată
        self.ruleaza = False
        self._fundaluri = {}                         # fundalurile deja calculate (sunt lente)

        self._creeaza_panou_stanga()
        self._creeaza_grafic()
        self.protocol("WM_DELETE_WINDOW", self._inchide)
        self._schimba_problema()

    # ================================================================== construirea ferestrei
    def _creeaza_panou_stanga(self):
        panou = ttk.Frame(self, padding=8)
        panou.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(panou, text="Problema").pack(anchor="w")
        self.v_problema = tk.StringVar(value=PROBLEME[0])
        cb = ttk.Combobox(panou, textvariable=self.v_problema, values=PROBLEME, state="readonly", width=40)
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", lambda e: self._schimba_problema())

        ttk.Label(panou, text="Scenariul").pack(anchor="w", pady=(8, 0))
        self.v_scenariu = tk.StringVar()
        self.cb_scenariu = ttk.Combobox(panou, textvariable=self.v_scenariu, state="readonly", width=40)
        self.cb_scenariu.pack(fill=tk.X)
        self.cb_scenariu.bind("<<ComboboxSelected>>", lambda e: self.reseteaza())

        ttk.Label(panou, text="Varianta PSO").pack(anchor="w", pady=(8, 0))
        self.v_varianta = tk.StringVar(value="Toate 3 (comparație)")
        cb = ttk.Combobox(panou, textvariable=self.v_varianta, values=list(VARIANTE),
                          state="readonly", width=40)
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", lambda e: self.reseteaza())

        cadru = ttk.LabelFrame(panou, text="Parametrii PSO", padding=6)
        cadru.pack(fill=tk.X, pady=8)
        self.campuri = {}
        for rand, (cheie, eticheta, implicit) in enumerate(CAMPURI_PARAMETRI):
            ttk.Label(cadru, text=eticheta).grid(row=rand, column=0, sticky="w", pady=1)
            var = tk.StringVar(value=str(implicit))
            ttk.Entry(cadru, textvariable=var, width=8).grid(row=rand, column=1, padx=(6, 0), pady=1)
            self.campuri[cheie] = var

        butoane = ttk.Frame(panou)
        butoane.pack(fill=tk.X)
        self.bt_start = ttk.Button(butoane, text="▶ Start", command=self._start_pauza)
        self.bt_start.pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(butoane, text="Un pas", command=self._un_pas).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(butoane, text="Resetează", command=self.reseteaza).pack(side=tk.LEFT, expand=True, fill=tk.X)

    def _creeaza_grafic(self):
        self.fig = Figure(figsize=(9, 7), dpi=96)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # ================================================================== problema și roiul
    def _este_problema_1(self):
        return self.v_problema.get() == PROBLEME[0]

    def _schimba_problema(self):
        scenarii = SCENARII_HIPOCENTRU if self._este_problema_1() else SCENARII_MODEL
        nume = [sc["nume"] for sc in scenarii]
        self.cb_scenariu["values"] = nume
        self.v_scenariu.set(nume[0])
        self.reseteaza()

    def _citeste_parametri(self):
        valori = {}
        for cheie, var in self.campuri.items():
            tip = int if cheie in CAMPURI_INTREGI else float
            valori[cheie] = tip(var.get().replace(",", "."))
        p = Parametri(**valori)
        if p.numar_particule < 2 or p.numar_iteratii < 1 or p.alfa_vmax <= 0:
            raise ValueError("Sunt necesare cel puțin 2 particule, 1 iterație și α > 0.")
        return p

    def reseteaza(self):
        """Creează problema din scenariul ales și câte un roi nou pentru fiecare variantă."""
        self._opreste()
        try:
            parametri = self._citeste_parametri()
        except ValueError as e:
            messagebox.showerror("Parametri invalizi", str(e))
            return
        idx = list(self.cb_scenariu["values"]).index(self.v_scenariu.get())
        if self._este_problema_1():
            date = genereaza_scenariu_hipocentru(idx, self.model)
            self.problema = ProblemaHipocentru(date, self.model, self.tabel)
        else:
            date = genereaza_scenariu_model(idx, self.model)
            self.problema = ProblemaModelViteza(date)
        # același seed: toate variantele pornesc din aceeași populație inițială
        self.roiuri = [PSO(self.problema, parametri, t, seed=0) for t in VARIANTE[self.v_varianta.get()]]
        self._deseneaza_tot()

    # ================================================================== desenare
    def _coordonate_2d(self, X):
        """Ce coordonate se văd pe grafic: (E, N) la problema 1, doi parametri la problema 2."""
        i, j = (0, 1) if self._este_problema_1() else AXE_PROBLEMA_2
        return X[:, [i, j]]

    def _fundal(self):
        """Funcția obiectiv pe o grilă (zonele închise = cost mic). Se calculează o singură dată."""
        cheie = (self.v_problema.get(), self.v_scenariu.get())
        if cheie not in self._fundaluri:
            if self._este_problema_1():
                self._fundaluri[cheie] = self.problema.harta_fundal()
            else:
                self._fundaluri[cheie] = self.problema.harta_fundal(*AXE_PROBLEMA_2)
        return self._fundaluri[cheie]

    def _deseneaza_tot(self):
        """Desenează o singură dată tot ce nu se mișcă: fundalul, stațiile, soluția adevărată."""
        self.fig.clear()
        n = len(self.roiuri)
        grila = self.fig.add_gridspec(2, n, height_ratios=[2.2, 1], hspace=0.35, wspace=0.35,
                                      left=0.07, right=0.98, top=0.95, bottom=0.08)
        extent, harta = self._fundal()
        adevarat = self.problema.solutie_adevarata()
        p1 = self._este_problema_1()
        i, j = (0, 1) if p1 else AXE_PROBLEMA_2

        self.axe, self.puncte, self.stele = [], [], []
        for k, pso in enumerate(self.roiuri):
            ax = self.fig.add_subplot(grila[0, k])
            ax.imshow(harta, extent=extent, origin="lower", aspect="auto", cmap="Greys_r",
                      norm=LogNorm(vmin=max(harta.min(), 1e-4), vmax=harta.max()),
                      interpolation="bilinear")
            if p1:
                ax.scatter(self.problema.Es, self.problema.Ns, marker="^", s=50, c="white",
                           edgecolors="k", label="stații")
                ax.set_aspect("equal", adjustable="box")
            if adevarat is not None:
                ax.scatter(*self._coordonate_2d(adevarat[None, :])[0], marker="X", s=150, c="red",
                           edgecolors="white", label="soluția adevărată", zorder=5)
            self.puncte.append(ax.scatter([], [], s=25, c=CULORI[pso.topologie], edgecolors="k",
                                          linewidths=0.3, label="particule", zorder=4))
            self.stele.append(ax.scatter([], [], marker="*", s=250, c="gold", edgecolors="k",
                                         label="cel mai bun", zorder=6))
            ax.set_xlim(pso.xmin[i], pso.xmax[i])
            ax.set_ylim(pso.xmin[j], pso.xmax[j])
            ax.set_xlabel(self.problema.nume_dimensiuni[i])
            ax.set_ylabel(self.problema.nume_dimensiuni[j])
            self.axe.append(ax)
        self.axe[0].legend(fontsize=7, loc="upper left")

        self.ax_conv = self.fig.add_subplot(grila[1, :])
        self.linii_conv = []
        for pso in self.roiuri:
            (linie,) = self.ax_conv.plot([], [], color=CULORI[pso.topologie], lw=2,
                                         label=NUME_TOPOLOGII[pso.topologie])
            self.linii_conv.append(linie)
        self.ax_conv.set_yscale("log")
        self.ax_conv.set_xlim(0, self.roiuri[0].p.numar_iteratii)
        self.ax_conv.set_xlabel("Iterația")
        self.ax_conv.set_ylabel("Cel mai bun cost")
        self.ax_conv.grid(alpha=0.3)
        self.ax_conv.legend(fontsize=8)
        self._actualizeaza()

    def _actualizeaza(self):
        """La fiecare cadru: mută particulele și actualizează graficul de convergență."""
        for ax, puncte, stea, pso in zip(self.axe, self.puncte, self.stele, self.roiuri):
            puncte.set_offsets(self._coordonate_2d(pso.pozitii()))
            stea.set_offsets(self._coordonate_2d(pso.solutie[None, :]))
            ax.set_title(f"{NUME_TOPOLOGII[pso.topologie]} – iterația {pso.iteratie}", fontsize=9)
        for linie, pso in zip(self.linii_conv, self.roiuri):
            linie.set_data(np.arange(len(pso.istoric_cost)), pso.istoric_cost)
        costuri = np.concatenate([pso.istoric_cost for pso in self.roiuri])
        self.ax_conv.set_ylim(costuri.min() * 0.8, costuri.max() * 1.2)
        self.canvas.draw_idle()

    # ================================================================== animația
    def _start_pauza(self):
        if self.ruleaza:
            self._opreste()
            return
        if all(pso.terminat for pso in self.roiuri):
            self.reseteaza()
        self.ruleaza = True
        self.bt_start.configure(text="⏸ Pauză")
        self._bucla()

    def _bucla(self):
        """O iterație PSO pentru fiecare roi, redesenare, apoi se reprogramează singură."""
        if not self.ruleaza:
            return
        for pso in self.roiuri:
            pso.pas()
        self._actualizeaza()
        if all(pso.terminat for pso in self.roiuri):
            self._opreste()
        else:
            self.after(PAUZA_MS, self._bucla)

    def _un_pas(self):
        self._opreste()
        for pso in self.roiuri:
            pso.pas()
        self._actualizeaza()

    def _opreste(self):
        self.ruleaza = False
        if hasattr(self, "bt_start"):
            self.bt_start.configure(text="▶ Start")

    def _inchide(self):
        self._opreste()
        self.destroy()


def porneste():
    app = Aplicatie()
    app.mainloop()