import csv
import os
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .geo import ProiectieLocala
from .model_viteza import ModelStratificat

# Punctul de referinta pentru scenariile sintetice: zona epicentrala Vrancea
LAT_VRANCEA, LON_VRANCEA = 45.70, 26.60

# (cod, nume, lat, lon) – coordonate aproximative ale localitatilor
LOCALITATI = {
    "FOC": ("Focșani", 45.70, 27.18),
    "BAC": ("Bacău", 46.57, 26.91),
    "BUZ": ("Buzău", 45.15, 26.82),
    "BRV": ("Brașov", 45.65, 25.60),
    "PLO": ("Ploiești", 44.94, 26.03),
    "GAL": ("Galați", 45.44, 28.05),
    "BRA": ("Brăila", 45.27, 27.96),
    "IAS": ("Iași", 47.16, 27.59),
    "PNT": ("Piatra Neamț", 46.93, 26.37),
    "ONE": ("Onești", 46.25, 26.77),
    "SFG": ("Sfântu Gheorghe", 45.86, 25.79),
    "RMS": ("Râmnicu Sărat", 45.38, 27.06),
    "TEC": ("Tecuci", 45.85, 27.42),
    "VAS": ("Vaslui", 46.64, 27.73),
    "BAR": ("Bârlad", 46.23, 27.67),
    "BUC": ("București", 44.43, 26.10),
    "SLO": ("Slobozia", 44.56, 27.37),
    "MCI": ("Miercurea Ciuc", 46.36, 25.80),
    "TGS": ("Târgu Secuiesc", 46.00, 26.14),
    "NEH": ("Nehoiu", 45.42, 26.30),
    "VRN": ("Vrâncioaia", 45.86, 26.73),
}


@dataclass
class Statie:
    cod: str
    lat: float
    lon: float
    nume: str = ""


@dataclass
class DateHipocentru:
    """Datele pentru problema 1: statii + timpi de sosire P/S pentru UN cutremur."""
    nume: str
    descriere: str
    statii: list
    idx_statie: np.ndarray          # pentru fiecare citire: indicele statiei
    este_s: np.ndarray              # pentru fiecare citire: True = faza S, False = faza P
    t_obs: np.ndarray               # timpii observati (s)
    proiectie: ProiectieLocala
    adevarat: dict = None           # {"lat","lon","z","t0"} daca se cunoaste (sintetic)
    referinta: dict = None          # solutie de referinta (ex. catalog ROMPLUS) – optional
    adevarat_oglinda: dict = None   # imaginea in oglinda a sursei (scenariul cu statii coliniare)
    jumatate_latura_km: float = 250.0

    def coordonate_statii_km(self):
        lat = np.array([s.lat for s in self.statii])
        lon = np.array([s.lon for s in self.statii])
        return self.proiectie.in_km(lat, lon)


@dataclass
class EvenimentCalibrare:
    nume: str
    lat: float
    lon: float
    z: float


@dataclass
class DateModelViteza:
    """Datele pentru problema 2: evenimente de calibrare cu pozitie cunoscuta,
    statii si timpii de sosire. t_obs are forma (nr_evenimente, nr_statii, 2) – P si S."""
    nume: str
    descriere: str
    statii: list
    evenimente: list
    t_obs: np.ndarray
    proiectie: ProiectieLocala
    model_adevarat: ModelStratificat = None
    distante: np.ndarray = field(default=None)   # (nr_evenimente, nr_statii) km
    adancimi: np.ndarray = field(default=None)   # (nr_evenimente,) km


# ====================================================================== utilitare
def statii_din_coduri(coduri):
    return [Statie(c, LOCALITATI[c][1], LOCALITATI[c][2], LOCALITATI[c][0]) for c in coduri]


def statii_pe_linie(p1, p2, n, prefix="L"):
    """n statii perfect coliniare intre punctele p1=(lat,lon) si p2=(lat,lon)."""
    st = []
    for k, f in enumerate(np.linspace(0, 1, n)):
        lat = p1[0] + f * (p2[0] - p1[0])
        lon = p1[1] + f * (p2[1] - p1[1])
        st.append(Statie(f"{prefix}{k + 1}", lat, lon, f"Statie liniara {k + 1}"))
    return st


def calculeaza_timpi(model, statii, proiectie, lat, lon, z, t0, folosire_s=True):
    """Timpii teoretici P (si S) la toate statiile pentru o sursa data."""
    Es, Ns = proiectie.in_km([s.lat for s in statii], [s.lon for s in statii])
    E0, N0 = proiectie.in_km(lat, lon)
    delta = np.hypot(Es - E0, Ns - N0)
    tp = t0 + model.timp_p(delta, np.full_like(delta, z))
    idx = np.arange(len(statii))
    if not folosire_s:
        return idx, np.zeros(len(statii), bool), tp
    ts = t0 + model.timp_p(delta, np.full_like(delta, z)) * model.raport_vp_vs
    return (np.concatenate([idx, idx]),
            np.concatenate([np.zeros(len(statii), bool), np.ones(len(statii), bool)]),
            np.concatenate([tp, ts]))


# ====================================================================== scenarii problema 1
RETEA_DENSA = ["FOC", "BAC", "BUZ", "BRV", "PLO", "GAL", "BRA", "PNT",
               "ONE", "SFG", "RMS", "TEC", "BAR", "MCI", "NEH", "VRN"]

SCENARII_HIPOCENTRU = [
    {
        "nume": "1. Retea densa (16 statii), cutremur intermediar",
        "descriere": "Cutremur tipic Vrancea la 130 km adancime, inconjurat de statii. "
                     "Toate variantele PSO ar trebui sa gaseasca solutia.",
        "statii": lambda: statii_din_coduri(RETEA_DENSA),
        "sursa": (45.75, 26.62, 130.0),
    },
    {
        "nume": "2. Statii coliniare (5 statii) – problema prost conditionata",
        "descriere": "Statiile sunt pe o dreapta: sursa si imaginea ei in oglinda fata de dreapta "
                     "explica identic datele, iar intre ele distanta fata de dreapta si adancimea "
                     "se compenseaza. Functia obiectiv are o vale lunga si aproape plata de-a "
                     "lungul statiilor, in care roiul trebuie sa aleaga.",
        "statii": lambda: statii_pe_linie((45.10, 25.70), (46.10, 27.60), 5),
        "sursa": (45.88, 26.38, 100.0),
        "oglinda": True,
    },
    {
        "nume": "3. Sursa in afara retelei (Dobrogea de nord)",
        "descriere": "Toate statiile sunt la vest/nord de sursa; adancimea si momentul "
                     "producerii sunt slab determinate (compromis z–t0).",
        "statii": lambda: statii_din_coduri(["BRV", "SFG", "MCI", "TGS", "PNT", "BAC",
                                             "ONE", "IAS", "VAS", "NEH", "PLO"]),
        "sursa": (45.20, 28.40, 25.0),
    },
]


def genereaza_scenariu_hipocentru(index, model, sigma=0.2, seed=1):
    """Construieste datele sintetice: timpi teoretici + zgomot gaussian."""
    sc = SCENARII_HIPOCENTRU[index]
    rng = np.random.default_rng(seed)
    statii = sc["statii"]()
    proiectie = ProiectieLocala(LAT_VRANCEA, LON_VRANCEA)
    lat, lon, z = sc["sursa"]
    t0 = 0.0
    idx, este_s, t = calculeaza_timpi(model, statii, proiectie, lat, lon, z, t0)
    # zgomotul citirilor: undele S se citesc mai greu decat P (zgomot dublu)
    t = t + rng.normal(0.0, sigma, size=t.shape) * np.where(este_s, 2.0, 1.0)
    oglinda = None
    if sc.get("oglinda"):
        # reflexia epicentrului fata de dreapta pe care se afla statiile
        Es, Ns = proiectie.in_km([s.lat for s in statii], [s.lon for s in statii])
        p0 = np.array([Es[0], Ns[0]])
        u = np.array([Es[-1] - Es[0], Ns[-1] - Ns[0]])
        u /= np.linalg.norm(u)
        v = np.array(proiectie.in_km(lat, lon), dtype=float) - p0
        Eo, No = p0 + 2 * (v @ u) * u - v
        lat_o, lon_o = proiectie.in_grade(Eo, No)
        oglinda = {"lat": float(lat_o), "lon": float(lon_o), "z": z, "t0": t0}
    return DateHipocentru(
        nume=sc["nume"], descriere=sc["descriere"], statii=statii,
        idx_statie=idx, este_s=este_s, t_obs=t, proiectie=proiectie,
        adevarat={"lat": lat, "lon": lon, "z": z, "t0": t0},
        adevarat_oglinda=oglinda)


# ====================================================================== scenarii problema 2
SCENARII_MODEL = [
    {
        "nume": "1. Calibrare: 2 explozii + 3 crustale + 4 intermediare",
        "descriere": "Evenimente cu pozitie cunoscuta la adancimi variate: exploziile si "
                     "cutremurele crustale constrang scoarta, cele intermediare mantaua.",
        "evenimente": [
            EvenimentCalibrare("Explozie cariera N", 46.90, 26.10, 0.5),
            EvenimentCalibrare("Explozie cariera S", 44.95, 26.60, 0.5),
            EvenimentCalibrare("Crustal Focșani", 45.80, 27.10, 8.0),
            EvenimentCalibrare("Crustal Brașov", 45.70, 25.75, 18.0),
            EvenimentCalibrare("Crustal Galați", 45.50, 27.90, 30.0),
            EvenimentCalibrare("Vrancea 70 km", 45.78, 26.75, 70.0),
            EvenimentCalibrare("Vrancea 100 km", 45.70, 26.62, 100.0),
            EvenimentCalibrare("Vrancea 130 km", 45.66, 26.55, 130.0),
            EvenimentCalibrare("Vrancea 160 km", 45.60, 26.45, 160.0),
        ],
    },
    {
        "nume": "2. Calibrare: doar cutremure intermediare",
        "descriere": "Fara evenimente superficiale, grosimile straturilor din scoarta sunt "
                     "slab constranse: multe modele explica la fel de bine datele.",
        "evenimente": [
            EvenimentCalibrare("Vrancea 70 km", 45.78, 26.75, 70.0),
            EvenimentCalibrare("Vrancea 100 km", 45.70, 26.62, 100.0),
            EvenimentCalibrare("Vrancea 130 km", 45.66, 26.55, 130.0),
            EvenimentCalibrare("Vrancea 160 km", 45.60, 26.45, 160.0),
        ],
    },
]


def genereaza_scenariu_model(index, model_adevarat, sigma=0.2, seed=1):
    sc = SCENARII_MODEL[index]
    rng = np.random.default_rng(seed)
    statii = statii_din_coduri(RETEA_DENSA + ["IAS", "BUC", "VAS", "SLO"])
    proiectie = ProiectieLocala(LAT_VRANCEA, LON_VRANCEA)
    Es, Ns = proiectie.in_km([s.lat for s in statii], [s.lon for s in statii])
    ev = sc["evenimente"]
    dist = np.zeros((len(ev), len(statii)))
    adanc = np.array([e.z for e in ev])
    for k, e in enumerate(ev):
        E0, N0 = proiectie.in_km(e.lat, e.lon)
        dist[k] = np.hypot(Es - E0, Ns - N0)
    tp = model_adevarat.timp_p(dist, np.repeat(adanc[:, None], len(statii), axis=1))
    t = np.stack([tp, tp * model_adevarat.raport_vp_vs], axis=-1)
    # momentele producerii nu sunt folosite de algoritm (se elimina prin mediana)
    t0 = rng.uniform(0.0, 10.0, size=len(ev))
    t = t + t0[:, None, None]
    t = t + rng.normal(0.0, sigma, size=t.shape) * np.array([1.0, 2.0])
    return DateModelViteza(nume=sc["nume"], descriere=sc["descriere"], statii=statii,
                           evenimente=ev, t_obs=t, proiectie=proiectie,
                           model_adevarat=model_adevarat, distante=dist, adancimi=adanc)


# ====================================================================== CSV (date reale)
def _citeste_csv(cale):
    with open(cale, newline="", encoding="utf-8-sig") as f:
        return [{k.strip().lower(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def _timp_in_secunde(valori):
    """Accepta fie secunde (numere), fie date ISO (2024-09-16T14:40:45.12)."""
    try:
        return np.array([float(v) for v in valori])
    except ValueError:
        dt = [datetime.fromisoformat(v.replace("Z", "")) for v in valori]
        ref = min(dt)
        return np.array([(d - ref).total_seconds() for d in dt])


def incarca_hipocentru_csv(folder):
    """Incarca un cutremur real dintr-un folder cu:
       statii.csv   : cod,lat,lon
       citiri.csv   : statie,faza,timp        (faza = P sau S; timp in secunde sau ISO)
       referinta.csv: lat,lon,adancime        (optional – ex. solutia din catalogul ROMPLUS)
    """
    statii_rows = _citeste_csv(os.path.join(folder, "statii.csv"))
    statii = [Statie(r["cod"].upper(), float(r["lat"]), float(r["lon"]), r.get("nume", ""))
              for r in statii_rows]
    index = {s.cod: i for i, s in enumerate(statii)}
    citiri = _citeste_csv(os.path.join(folder, "citiri.csv"))
    pastrate = [r for r in citiri if r["statie"].upper() in index and r["faza"].upper() in ("P", "S")]
    if len(pastrate) < 4:
        raise ValueError("Sunt necesare cel putin 4 citiri P/S ale unor statii din statii.csv")
    idx = np.array([index[r["statie"].upper()] for r in pastrate])
    este_s = np.array([r["faza"].upper() == "S" for r in pastrate])
    t = _timp_in_secunde([r["timp"] for r in pastrate])
    # referinta proiectiei: statia cu prima sosire P (aproape de epicentru)
    p_idx = np.where(~este_s)[0] if np.any(~este_s) else np.arange(len(t))
    prima = statii[idx[p_idx[np.argmin(t[p_idx])]]]
    proiectie = ProiectieLocala(prima.lat, prima.lon)
    referinta = None
    cale_ref = os.path.join(folder, "referinta.csv")
    if os.path.exists(cale_ref):
        r = _citeste_csv(cale_ref)[0]
        referinta = {"lat": float(r["lat"]), "lon": float(r["lon"]), "z": float(r["adancime"])}
    return DateHipocentru(
        nume=f"Date incarcate: {os.path.basename(os.path.normpath(folder))}",
        descriere=f"{len(statii)} statii, {len(t)} citiri ({int(np.sum(~este_s))} P, "
                  f"{int(np.sum(este_s))} S).",
        statii=statii, idx_statie=idx, este_s=este_s, t_obs=t, proiectie=proiectie,
        referinta=referinta)


def salveaza_hipocentru_csv(date: DateHipocentru, folder):
    """Exporta un scenariu in formatul acceptat de `incarca_hipocentru_csv`."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "statii.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cod", "lat", "lon", "nume"])
        for s in date.statii:
            w.writerow([s.cod, f"{s.lat:.5f}", f"{s.lon:.5f}", s.nume])
    with open(os.path.join(folder, "citiri.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["statie", "faza", "timp"])
        for i, s, t in zip(date.idx_statie, date.este_s, date.t_obs):
            w.writerow([date.statii[i].cod, "S" if s else "P", f"{t:.3f}"])
    sursa = date.adevarat or date.referinta
    if sursa:
        with open(os.path.join(folder, "referinta.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["lat", "lon", "adancime"])
            w.writerow([f"{sursa['lat']:.4f}", f"{sursa['lon']:.4f}", f"{sursa['z']:.1f}"])
