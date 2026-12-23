import numpy as np

Z_MIN = 1e-3            #km; adancimea minima e 1 m (0,001 km) pentru a evita diviziunea la zero (z=0)
NR_ITERATII_BISECTIE = 50 #bisectia se face la 50 de pasi , intervalul se injumatateste la fiecare pas , precizia e buna 
THETA_MAX = np.pi / 2 - 1e-9 #unghiul maxim , putin sub 90 , cos de 90 e 0 si da diviziune la zero



#daca un cutremur are loc la adincimea z iar statia se afla la distanta delta, atunci in cate secunde ajunge unda la statie

class ModelStratificat:
    

    def __init__(self, topuri, vp, raport_vp_vs=1.73):

        #salveaza adancimile la care incep straturile si vitezele undelor P in fiecare strat si raportul Vp/Vs
        self.topuri = np.asarray(topuri, dtype=float)
        self.vp = np.asarray(vp, dtype=float)
        self.raport_vp_vs = float(raport_vp_vs)

        #trebuie sa existe cate o viteza pentru fiecare strat
        if self.topuri.ndim != 1 or self.topuri.shape != self.vp.shape:
            raise ValueError("topuri și vp trebuie să aibă aceeași lungime")


        #primul strat incepe de la 0 , adancimile cresc iar vitezele sunt pozitive
        #np.diff diferentele intre vecini
        if self.topuri[0] != 0 or np.any(np.diff(self.topuri) <= 0):
            raise ValueError("topurile trebuie să înceapă cu 0 și să fie strict crescătoare")
        if np.any(self.vp <= 0):
            raise ValueError("vitezele trebuie să fie pozitive")

        #baza unui strat este topul urmatorului iar ultimul merge la infinit 
        #[0,15,40] -> [15,40,inf]
        self.baze = np.append(self.topuri[1:], np.inf)


    #modelul orientativ cu 3 straturi 
    #static method permite apelul fara obiect 
    @staticmethod
    def referinta():
        
        return ModelStratificat(topuri=[0.0, 15.0, 40.0], vp=[6.0, 6.7, 8.0], raport_vp_vs=1.73)


    #textul de afisat 
    #cate o linie pentru fiecare strat apoi Vp/Vs
    def descriere(self):
        linii = []
        for k in range(len(self.vp)):
            baza = "∞" if np.isinf(self.baze[k]) else f"{self.baze[k]:.1f}"
            linii.append(f"  {self.topuri[k]:6.1f} – {baza:>6} km : Vp = {self.vp[k]:.2f} km/s")
        linii.append(f"  Vp/Vs = {self.raport_vp_vs:.3f}")
        return "\n".join(linii)




    #unda urca de la sursa la statie , nu stim sub ce unghi pleaca asa ca il cautam prin bisectie
    def _timp_direct(self, delta, z):

        #aplica adancimea minima
        #[None, :] face din vector o matrice cu o linie , ca sa calculam toate perechile deodata 
        #linii - perechi coloane - straturi 
        z = np.maximum(z, Z_MIN)
        top = self.topuri[None, :]
        baza = self.baze[None, :]


        #h cati km pe verticala parcurge unda in fiecare strat , activ = True daca unda trece prin strat
        h = np.clip(np.minimum(z[:, None], baza) - top, 0.0, None)
        activ = h > 0


        #vmax cea mai mare viteza intalnita pe drum , un singur unghi le determina pe toate
        v = self.vp[None, :]
        vmax = np.max(np.where(activ, v, 0.0), axis=1)
        raport = np.where(activ, v / vmax[:, None], 0.0)   # sin(o_k) = sin(o_max) · v_k / vmax  lege Snell



        #marcheaza stratul cel mai rapid  
        #nu se foloseste == din cauza erorilor de rotunjire
        este_max = activ & (np.abs(raport - 1.0) < 1e-12)



        #calculeaza sinusul(Shell) si cosinusul (Shell) in fiecare strat 
        #clip evita impartirea la 0 
        #in stratul cel mai rapid folosim cos direct pentru ca e mai precis aproape de 90
        def sin_cos(theta):
            s = np.sin(theta)[:, None] * raport
            c = np.sqrt(np.clip(1.0 - s * s, 1e-300, None))
            
            c = np.where(este_max, np.cos(theta)[:, None], c)
            return s, c



        #unghiul cautat e intre 0 si THETA_MAX/aproape 90 
        lo = np.zeros_like(delta)
        hi = np.full_like(delta, THETA_MAX)

        #incearca unghiul din mijloc  X distanta la care ar iesi unda la suprafata 
        for _ in range(NR_ITERATII_BISECTIE):
            mij = 0.5 * (lo + hi)
            s, c = sin_cos(mij)
            X = np.sum(h * s / c, axis=1)

            #daca a ajuns prea departe unghiul e prea mare si coboara hi altfel urca lo
            prea_departe = X > delta
            hi = np.where(prea_departe, mij, hi)
            lo = np.where(prea_departe, lo, mij)

        #cu unghiul gasit calculeaza timpul de parcurs in fiecare strat si le aduna
        s, c = sin_cos(0.5 * (lo + hi))
        return np.sum(h / (v * c), axis=1)





    #unda coboara pana la un strat mai rapid , merge de a lungul lui apoi urca la statie
    def _timp_refractat(self, delta, z):

        #porneste cu timp infinit (nu exista inca o astfel de unda) si incearca fiecare interfata
        #zm adancimea ei 
        #vm viteza de sub ea
        T = np.full_like(delta, np.inf)
        for m in range(1, len(self.vp)):
            zm, vm = self.topuri[m], self.vp[m]


            #daca stratul de dedesubt nu e mai rapid decat toate cele de deasupra , fenomenul nu apare si il sare
            if vm <= np.max(self.vp[:m]):
                continue  


            #vitezele de deasupra , apoi sinusul si cosinusul unghiului razei in fiecare strat 
            vk = self.vp[:m]
            q = vk / vm
            cos_k = np.sqrt(1.0 - q * q)


            #grosimile drumurilor
            #drumul statie -> interfata urcare
            #drumul sursa -> interfata coborare
            #suma lor e drumul total , timpul e distanta / viteza in fiecare strat
            h_statie = self.baze[:m] - self.topuri[:m]
            
            h_sursa = np.clip(np.minimum(self.baze[:m], zm)[None, :]
                              - np.maximum(self.topuri[:m][None, :], z[:, None]), 0.0, None)
            hs = h_statie[None, :] + h_sursa


            #timpul = distanta parcursa cu viteza vm plus intarzierea de la urcare si coborare
            t = delta / vm + np.sum(hs * cos_k / vk, axis=1)


            #x_critic - distanta minima la care poate exista unda 
            #valida daca sursa nu e sub interfata si statia nu e mai aproape decat distanta critica
            x_critic = np.sum(hs * q / cos_k, axis=1)
            valid = (z <= zm) & (delta >= x_critic)
            T = np.where(valid, np.minimum(T, t), T)
        return T





    #aduce delta si z la aceasi forma , retine forma si le transforma in vectori 1D
    def timp_p(self, delta, z):
        
        delta, z = np.broadcast_arrays(np.asarray(delta, dtype=float), np.asarray(z, dtype=float))
        forma = delta.shape
        d = delta.ravel().astype(float)
        zz = z.ravel().astype(float)

        #ia unda care ajunge prima apoi revine la forma initiala
        T = np.minimum(self._timp_direct(d, zz), self._timp_refractat(d, zz))
        return T.reshape(forma)


    #pentru faza S inmulteste timpul P cu raportul Vp/Vs , fiindca undele S merg mai incet decat cele P
    def timp(self, delta, z, faza="P"):
        T = self.timp_p(delta, z)
        return T * self.raport_vp_vs if faza.upper() == "S" else T


class TabelTimpi:

    #pso cere timpi de foarte multe ori asa ca ii calculam o data pe grila si apoi doar ii citim 
    def __init__(self, model: ModelStratificat, delta_max=700.0, z_max=260.0, pas=1.0):
        self.model = model
        self.pas = float(pas)
        self.delta_max = float(delta_max)
        self.z_max = float(z_max)


        #distantele 0-700 si adancimile 0-260 km cu pasul de 1 km , 
        #nd si nz = cate valori are fiecare
        # +pas/2 include si capatul 
        d = np.arange(0.0, delta_max + pas / 2, pas)
        zz = np.arange(0.0, z_max + pas / 2, pas)
        self.nd, self.nz = len(d), len(zz)


        #creeaza toate combinatiile(distanta,adancime) pregateste rezultatul si turteste grila in vectori 1D
        D, Z = np.meshgrid(d, zz)               # tabel[j, i] = T(delta_i, z_j)
        T = np.empty(D.size)
        bucata = 20000                           # calcul pe bucati, pentru memorie redusa
        Df, Zf = D.ravel(), Z.ravel()

        #calculeaza cate 20 000 de timpi odata si apoi refa tabelul
        for s in range(0, D.size, bucata):
            T[s:s + bucata] = model.timp_p(Df[s:s + bucata], Zf[s:s + bucata])
        self.tabel = T.reshape(D.shape)



    #limiteaza valorile la marginile tabelului si le transforma in pozitii in tabel
    def timp_p(self, delta, z):
        fd = np.clip(np.asarray(delta, dtype=float), 0.0, self.delta_max) / self.pas
        fz = np.clip(np.asarray(z, dtype=float), 0.0, self.z_max) / self.pas


        #i j celula in care cade punctul , -2 ca sa existe mereu vecinul i+1 
        #a b pozitia in celula , intre 0 si 1
        i = np.minimum(fd.astype(int), self.nd - 2)
        j = np.minimum(fz.astype(int), self.nz - 2)
        a = fd - i
        b = fz - j


        #media celor 4 colturi ale celulei , in care coltul mai apropiat conteaza mai mult 
        #interpolare biliniara 
        t = self.tabel
        return ((1 - a) * (1 - b) * t[j, i] + a * (1 - b) * t[j, i + 1]
                + (1 - a) * b * t[j + 1, i] + a * b * t[j + 1, i + 1])
