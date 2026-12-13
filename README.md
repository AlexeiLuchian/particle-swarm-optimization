# SeismoSwarm

**Localizarea cutremurelor și determinarea structurii scoarței în zona Vrancea cu optimizarea de tip roi de particule (PSO)**

Tema 6: *Optimizarea de tip roi de particule (Particle Swarm Optimization)*.

## Echipa (grupa 1407A)

- Luchian Alexei
- Ghiorghiu Teodor
- Muscă Ștefan-Alexandru

## Descrierea proiectului

Când are loc un cutremur, undele seismice (P și S) ajung la stațiile de înregistrare la momente diferite. Pornind de la acești timpi de sosire, ne propunem să rezolvăm cu algoritmul PSO două probleme inverse din seismologie:

1. **Localizarea hipocentrului.** Cunoscând pozițiile stațiilor și timpii de sosire ai undelor P și S, căutăm poziția epicentrului (latitudine, longitudine), adâncimea focarului și momentul producerii cutremurului. O particulă va fi un vector real *(E, N, z, t0)*, unde E și N sunt coordonatele epicentrului spre est și spre nord, z este adâncimea hipocentrului, iar t0 este momentul producerii cutremurului.
2. **Determinarea modelului de viteză al scoarței.** Pornind de la evenimente cu poziție cunoscută, căutăm vitezele undelor în straturile scoarței și grosimile acestor straturi. O particulă va fi un vector real *(Vp1, Vp2, Vp3, h1, h2, Vp/Vs)*, unde Vp1, Vp2 și Vp3 sunt vitezele undei P în cele trei straturi ale scoarței, h1 și h2 sunt grosimile primelor două straturi, iar Vp/Vs este raportul dintre viteza undei P și cea a undei S, din care se calculează vitezele undei S.

## Ce urmează să implementăm

- **Algoritmul PSO standard din curs**, cu reprezentare reală a soluțiilor (poziție, viteză, optim personal, optim social, inerție, limitarea vitezei și a domeniului).
- **Trei variante ale algoritmului**, pe care le vom compara:
  - **gbest**: fiecare particulă urmează cel mai bun punct găsit de tot roiul;
  - **lbest cu vecinătate socială**: vecinii sunt aleși după indice, pe un inel fix;
  - **lbest cu vecinătate geografică**: vecinii sunt cele mai apropiate particule din spațiul de căutare.
- **Modelul fizic**: calculul timpilor de propagare ai undelor directe și refractate într-o scoarță cu mai multe straturi (legea lui Snell):
  - https://en.wikipedia.org/wiki/Seismic_refraction 
- **Scenarii de test cu date sintetice**: rețele de stații dense sau rare, stații aliniate, măsurători cu erori mari, surse în afara rețelei.
- **O interfață grafică** cu **animație 2D a roiului**. În animație se vor vedea stațiile, particulele, cea mai bună soluție găsită și soluția adevărată, peste harta funcției obiectiv, împreună cu graficul de convergență.
