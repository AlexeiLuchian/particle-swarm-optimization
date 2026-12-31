import numpy as np

from .date import DateHipocentru, DateModelViteza
from .model_viteza import ModelStratificat, TabelTimpi

#cele 3 feluri de a masura eroare si pragul pentru huber
FUNCTII_COST = ("L1", "L2", "Huber")
DELTA_HUBER = 0.5  # s

#L1 media erorilor in modul(robusta outlieri)
#L2 media patratelor erorilor(sensibila la outlieri)

def cost_reziduuri(r, tip="L1", axis=None):
    if tip == "L1":
        return np.mean(np.abs(r), axis=axis)
    if tip == "L2":
        return np.mean(r * r, axis=axis)
    #patratic pentru erori sub 0,5 s , liniar peste
    a = np.abs(r)
    return np.mean(np.where(a <= DELTA_HUBER, 0.5 * a * a, DELTA_HUBER * (a - 0.5 * DELTA_HUBER)), axis=axis)

#constanta care , scazuta din reziduuri, da costul minim: media pentru L2, mediana pentru L1/Huber
def centru_reziduuri(r, tip, axis):
    return np.mean(r, axis=axis) if tip == "L2" else np.median(r, axis=axis)
    

# interfata comuna 
class Problema:
    #ce trebuie sa completeze fiecare problema 
    #numele dimensiunile si limitele
    nume = ""
    nume_dimensiuni = []
    xmin = None
    xmax = None
    
    @property
    def dimensiune(self):
        return len(self.nume_dimensiuni)

    #limitele unei singure dimensiuni, respectiv ale tuturor
    #copy() nu modifica originalul
    def domeniu(self, i):
        return self.xmin[i], self.xmax[i]

    def limite(self):
        return self.xmin.copy(), self.xmax.copy()

    #fiecare problema trebuie sa-si scrie propria functie daca nu eroare
    def functie_obiectiv(self, x):
        raise NotImplementedError


# problema 1 : stiu straturile , caut unde a fost cutremurul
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



#problema 2 : stiu unde au fost cutremurele si caut straturile
class ProblemaModelViteza(Problema):
    nume_dimensiuni = ["v1 (km/s)", "v2 (km/s)", "v3 (km/s)", "h1 (km)", "h2 (km)", "Vp/Vs"]

    def __init__(self, date: DateModelViteza):
        self.date = date
        self.xmin = np.array([5.0, 6.0, 7.5, 5.0, 10.0, 1.60])
        self.xmax = np.array([6.5, 7.5, 8.6, 25.0, 35.0, 1.90])

    def reziduuri(self, x):
        #construim modelul propus de particula
        v1, v2, v3, h1, h2, raport = x
        model = ModelStratificat([0.0, h1, h1 + h2], [v1, v2, v3], raport)

        r = np.zeros(self.date.t_obs.shape)
        for i in range(len(self.date.adancimi)):          # pentru fiecare cutremur
            tp = model.timp_p(self.date.distante[i], self.date.adancimi[i])
            ts = tp * raport
            r[i, :, 0] = self.date.t_obs[i, :, 0] - tp    # diferentele pentru P
            r[i, :, 1] = self.date.t_obs[i, :, 1] - ts    # diferentele pentru S
            r[i] = r[i] - np.median(r[i])                 # nu stim ora cutremurului, o eliminam
        return r

    def functie_obiectiv(self, x):
        return float(cost_reziduuri(self.reziduuri(x)))

    def solutie_adevarata(self):
        m = self.date.model_adevarat
        h1 = m.topuri[1]
        h2 = m.topuri[2] - m.topuri[1]
        return np.array([m.vp[0], m.vp[1], m.vp[2], h1, h2, m.raport_vp_vs])

    #fundalul animatiei: variaza doar 2 valori, restul raman cele adevarate
    def harta_fundal(self, ix, iy, n=25):
        X = np.linspace(self.xmin[ix], self.xmax[ix], n)
        Y = np.linspace(self.xmin[iy], self.xmax[iy], n)
        harta = np.zeros((n, n))
        for j in range(n):
            for i in range(n):
                p = self.solutie_adevarata()
                p[ix] = X[i]
                p[iy] = Y[j]
                harta[j, i] = self.functie_obiectiv(p)
        extent = (self.xmin[ix], self.xmax[ix], self.xmin[iy], self.xmax[iy])
        return extent, harta