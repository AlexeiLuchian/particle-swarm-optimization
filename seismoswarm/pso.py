from dataclasses import dataclass

import numpy as np

TOPOLOGII = ("gbest", "lbest-social", "lbest-geografic")
NUME_TOPOLOGII = {"gbest": "gbest", "lbest-social": "lbest social", "lbest-geografic": "lbest geografic"}


@dataclass
class Parametri:
    numar_particule: int = 30
    numar_iteratii: int = 150
    w_initial: float = 0.9       # w scade liniar de la w_initial la w_final
    w_final: float = 0.4
    c1: float = 2.0              # increderea in ea insasi 
    c2: float = 2.0              # increderea in vecini 
    alfa_vmax: float = 0.1       # viteza max
    dimensiune_vecinatate: int = 3   # pentru lbest: 3 sau 5


class Particula:

    def __init__(self, pozitie, cost, viteza):
        self.pozitie = pozitie
        self.cost = cost                        # functia obiectv calculata pe pozitia actuala
        self.viteza = viteza
        self.optim_personal = pozitie.copy()
        self.cost_optim_personal = cost         #functia obiectiv calculata pe optim pers, ca sa nu o calcl de fiecare data 

#functie care limiteaza o val la un interval, e luat din curs din pseudocod
def limiteaza(valoare, minim, maxim):
    return np.minimum(np.maximum(valoare, minim), maxim)


class PSO:
    def __init__(self, problema, parametri: Parametri, topologie="gbest", seed=None):

        self.problema = problema    #problema 1 sau 2, aici e interfata

        self.p = parametri
        self.topologie = topologie

        self.rng = np.random.default_rng(seed) # generatorul de nr random

        self.xmin, self.xmax = problema.limite()
        self.viteza_maxima = parametri.alfa_vmax * (self.xmax - self.xmin) # formula din curs pag 30

        self.iteratie = 0

        self.roi = self._initializare()

        #caut cel mai mic optim printre toate particulele
        self.optim_social = self.roi[0]
        for particula in self.roi:
            if particula.cost_optim_personal < self.optim_social.cost_optim_personal:
                self.optim_social = particula

        if topologie == "lbest-social":
            self.vecini = self._vecinatati_sociale()
        elif topologie == "lbest-geografic":
            self.vecini = self._vecinatati_geografice()
        else:
            self.vecini = None

        self.istoric_cost = [self.cost_optim]           # cel mai bun cost dupa fiecare iteratie

    # initializare, vezi curs pag 36 
    def _initializare(self):
        roi = []
        D = self.problema.dimensiune
        for _ in range(self.p.numar_particule):
            pozitie = self.rng.uniform(self.xmin, self.xmax)          # pentru fiecare dimensiune x
            viteza = np.zeros(D)                                      # la inceput toate vitezele sunt 0
            cost = self.problema.functie_obiectiv(pozitie)
            roi.append(Particula(pozitie, cost, viteza))
        return roi

    # retutnez un vector de vectori cu toti vecinii fiecarei particule in functie de indice
    def _vecinatati_sociale(self):
        n = len(self.roi)
        k = self.p.dimensiune_vecinatate
        jum = k // 2                        #partea intreaga
        vecinatati = []
        for i in range(n):
            vecini_i = []
            for d in range(-jum, k - jum):
                vecin = (i + d) % n
                vecini_i.append(vecin)
            vecinatati.append(np.array(vecini_i))
        return vecinatati

    # retutnez un vector de vectori cu toti vecinii fiecarei particule in functie de 
    def _vecinatati_geografice(self):
        n = len(self.roi)
        k = self.p.dimensiune_vecinatate
        latime = self.xmax - self.xmin
        vecinatati = []
        #iau toate particulele (primul for) si le compar cu toate particulel (al 2 for), calculez distanta intre pozitii si impart la latime sa normalizez
        # aici pozitia nu e doar x, y, sunt toate coordonatele particulei (E, N, z, t0) sau (VP1, Vp2... pt a 2 problema) si normalizez ca sa compar fara unitate de masura
        for i in range(n):
            distante = []
            for j in range(n):
                diferenta = (self.roi[i].pozitie - self.roi[j].pozitie) / latime
                distante.append(np.sum(diferenta ** 2))  # asa se calculeza distanta euclidiana, dar nu mai fac radical ca a<b se pastreaza si ca a^2?<b^2 
            ordine = np.argsort(distante, kind="stable") # stable, daca 2 elemente sunt egale isi pastreaza ordinea originala din lista
            vecinatati.append(ordine[:k])
        return vecinatati

    # intoarce y pt paticula i (spre care e atrasa prin componeta sociala)
    def optim_social_pentru(self, i):
        if self.topologie == "gbest":
            return self.optim_social.optim_personal
        cel_mai_bun = self.vecini[i][0]
        for j in self.vecini[i]:
            if self.roi[j].cost_optim_personal < self.roi[cel_mai_bun].cost_optim_personal:
                cel_mai_bun = j
        return self.roi[cel_mai_bun].optim_personal

    # w scade liniar de 0.9 la 0.4 cum spune in curs 
    def ponderea_inertiei(self):
        if self.p.numar_iteratii == 1:
            return self.p.w_initial
        procent = self.iteratie / (self.p.numar_iteratii - 1)
        return self.p.w_initial - (self.p.w_initial - self.p.w_final) * procent

 # o iteratie completa a alg
    def pas(self):
       
        if self.terminat:
            return
        if self.topologie == "lbest-geografic":
            self.vecini = self._vecinatati_geografice()

        w = self.ponderea_inertiei()
        c1 = self.p.c1
        c2 = self.p.c2

        # enumerate iti da si particula si i
        for i, particula in enumerate(self.roi):
            r1 = self.rng.uniform(0.0, 1.0)
            r2 = self.rng.uniform(0.0, 1.0)
            y_hat = self.optim_social_pentru(i)

            #formula 
            particula.viteza = (w * particula.viteza
                                + c1 * r1 * (particula.optim_personal - particula.pozitie)
                                + c2 * r2 * (y_hat - particula.pozitie))
            
            particula.viteza = limiteaza(particula.viteza, -self.viteza_maxima, self.viteza_maxima)

            particula.pozitie = particula.pozitie + particula.viteza
            particula.pozitie = limiteaza(particula.pozitie, self.xmin, self.xmax)

            particula.cost = self.problema.functie_obiectiv(particula.pozitie)
            
            if particula.cost < particula.cost_optim_personal:
                particula.optim_personal = particula.pozitie.copy()
                particula.cost_optim_personal = particula.cost
                if particula.cost < self.optim_social.cost_optim_personal:
                    self.optim_social = particula        # actualizare imediată (asincronă)

        self.iteratie += 1
        self.istoric_cost.append(self.cost_optim)

    @property
    def terminat(self):
        return self.iteratie >= self.p.numar_iteratii

    @property
    def cost_optim(self):
        return self.optim_social.cost_optim_personal

    @property
    def solutie(self):
        return self.optim_social.optim_personal

    def pozitii(self):
        return np.array([q.pozitie for q in self.roi])
