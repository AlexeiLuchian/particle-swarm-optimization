import numpy as np

from .date import DateHipocentru
from .model_viteza import ModelStratificat, TabelTimpi


def cost_reziduuri(r, axis=None):
    return np.mean(np.abs(r), axis=axis)


# interfata comuna 
class Problema:
    @property
    def dimensiune(self):
        return len(self.nume_dimensiuni)

    def limite(self):
        return self.xmin.copy(), self.xmax.copy()


# prob 1
class ProblemaHipocentru(Problema):
    nume_dimensiuni = ["E (km)", "N (km)", "adancime z (km)", "t0 (s)"]
    Z_MAX = 220.0
    FEREASTRA_T0 = 60.0  

    def __init__(self, date: DateHipocentru, model: ModelStratificat, tabel: TabelTimpi):
        self.date = date
        self._timp = tabel.timp_p
        self.Es, self.Ns = date.coordonate_statii_km()
        self.idx = date.idx_statie
        self.t_obs = date.t_obs
        self.mult = np.where(date.este_s, model.raport_vp_vs, 1.0)
        L = date.jumatate_latura_km
        t_prim = float(np.min(self.t_obs))
        self.xmin = np.array([-L, -L, 0.0, t_prim - self.FEREASTRA_T0])
        self.xmax = np.array([L, L, self.Z_MAX, t_prim])

    def timpi_calculati(self, x):
        E, N, z, t0 = x
        delta = np.hypot(self.Es - E, self.Ns - N)                  
        tp = self._timp(delta, np.full_like(delta, z))                
        return t0 + tp[self.idx] * self.mult

    def reziduuri(self, x):
        return self.t_obs - self.timpi_calculati(x)

    def functie_obiectiv(self, x):
        return float(cost_reziduuri(self.reziduuri(x)))

  
    def solutie_adevarata(self):
        s = self.date.adevarat
        E, N = self.date.proiectie.in_km(s["lat"], s["lon"])
        return np.array([float(E), float(N), s["z"], s["t0"]])

    def harta_fundal(self, n=70, nr_adancimi=23):
        E = np.linspace(self.xmin[0], self.xmax[0], n)
        N = np.linspace(self.xmin[1], self.xmax[1], n)
        GE, GN = np.meshgrid(E, N)
        delta = np.hypot(GE.ravel()[:, None] - self.Es[None, :], GN.ravel()[:, None] - self.Ns[None, :])
        cel_mai_bun = np.full(GE.size, np.inf)
        for z in np.linspace(0.0, self.Z_MAX, nr_adancimi):
            tp = self._timp(delta, np.full_like(delta, z))
            r = self.t_obs[None, :] - tp[:, self.idx] * self.mult[None, :]
            t0 = np.clip(np.median(r, axis=1), self.xmin[3], self.xmax[3])
            c = cost_reziduuri(r - t0[:, None], axis=1)
            cel_mai_bun = np.minimum(cel_mai_bun, c)
        extent = (self.xmin[0], self.xmax[0], self.xmin[1], self.xmax[1])
        return extent, cel_mai_bun.reshape(GE.shape)
