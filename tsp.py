# TSP : meme graphe que ex3 (8 villes)
# resolu avec recherche tabou, colonie de fourmis (ACO) et essaim particulaire (PSO)
# on part toujours de la ville 1

import random
from itertools import permutations

distances = {
    (1, 2): 14, (1, 3): 15, (1, 8): 17,
    (2, 3): 13, (2, 4): 14, (2, 5): 20, (2, 8): 21,
    (3, 4): 11, (3, 5): 21, (3, 6): 17, (3, 7): 9, (3, 8): 9,
    (4, 5): 11, (4, 6): 10, (4, 7): 8, (4, 8): 20,
    (5, 6): 15, (5, 7): 18,
    (6, 7): 9,
    (7, 8): 13
}

cost = {}
for (a, b), d in distances.items():
    cost[a, b] = d
    cost[b, a] = d

villes = [1, 2, 3, 4, 5, 6, 7, 8]
n = 8
INF = float("inf")


def distance(tour):
    total = 0
    for i in range(len(tour)):
        a = tour[i]
        b = tour[(i + 1) % len(tour)]
        if (a, b) not in cost:
            return INF
        total += cost[a, b]
    return total


def tour_aleatoire():
    # on melange jusqu'a avoir un tour possible
    while True:
        t = villes[1:]
        random.shuffle(t)
        t = [1] + t
        if distance(t) != INF:
            return t


# ---------------- recherche tabou ----------------

def voisins(tour):
    # 2-opt : on inverse le morceau entre i et j
    res = []
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            v = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
            if distance(v) != INF:
                res.append((v, (i, j)))
    return res


def recherche_taboue(nb_iter=100, taille=7):
    actuelle = tour_aleatoire()
    meilleure = actuelle.copy()
    taboue = []
    hist = []
    for _ in range(nb_iter):
        candidats = voisins(actuelle)
        candidats.sort(key=lambda x: distance(x[0]))
        choisi = None
        for v, mvt in candidats:
            # aspiration : si c'est mieux que la meilleure on accepte meme si tabou
            if mvt not in taboue or distance(v) < distance(meilleure):
                choisi = (v, mvt)
                break
        if choisi is None:
            break
        actuelle, mvt = choisi
        taboue.append(mvt)
        if len(taboue) > taille:
            taboue.pop(0)
        if distance(actuelle) < distance(meilleure):
            meilleure = actuelle.copy()
        hist.append(distance(meilleure))
    return meilleure, distance(meilleure), hist


# ---------------- colonie de fourmis ----------------
# alpha = poids pheromone, beta = poids visibilite (1/d), rho = evaporation

def aco(nb_fourmis=20, nb_iter=100, alpha=1, beta=2, rho=0.5, Q=100):
    tau = {}
    for arc in cost:
        tau[arc] = 1.0
    meilleure = None
    best = INF
    hist = []

    for _ in range(nb_iter):
        tours = []
        for f in range(nb_fourmis):
            tour = [1]
            reste = villes[1:]
            while reste:
                x = tour[-1]
                possibles = [v for v in reste if (x, v) in cost]
                if len(possibles) == 0:
                    break  # la fourmi est bloquee
                p = [tau[x, v] ** alpha * (1 / cost[x, v]) ** beta for v in possibles]
                y = random.choices(possibles, weights=p)[0]
                tour.append(y)
                reste.remove(y)
            if len(tour) == n and distance(tour) != INF:
                L = distance(tour)
                tours.append((tour, L))
                if L < best:
                    best = L
                    meilleure = tour.copy()

        # evaporation puis depot
        for arc in tau:
            tau[arc] = (1 - rho) * tau[arc]
        for tour, L in tours:
            for i in range(n):
                a, b = tour[i], tour[(i + 1) % n]
                tau[a, b] += Q / L
                tau[b, a] += Q / L
        hist.append(best)

    return meilleure, best, hist


# ---------------- essaim particulaire ----------------
# version discrete : la vitesse c'est une liste de swaps
# x - y  -> les swaps pour passer de y a x
# c * v  -> on garde chaque swap avec une proba c

def swaps(cible, source):
    s = source.copy()
    res = []
    for i in range(n):
        if s[i] != cible[i]:
            j = s.index(cible[i])
            res.append((i, j))
            s[i], s[j] = s[j], s[i]
    return res


def appliquer(x, v):
    x = x.copy()
    for i, j in v:
        x[i], x[j] = x[j], x[i]
    return x


def pso(nb_part=30, nb_iter=100, w=0.5, c1=0.7, c2=0.9):
    X = [tour_aleatoire() for _ in range(nb_part)]
    V = [[] for _ in range(nb_part)]
    pbest = [x.copy() for x in X]
    gbest = min(pbest, key=distance).copy()
    hist = []

    for _ in range(nb_iter):
        for k in range(nb_part):
            v = [s for s in V[k] if random.random() < w]
            v += [s for s in swaps(pbest[k], X[k]) if random.random() < c1]
            v += [s for s in swaps(gbest, X[k]) if random.random() < c2]
            if random.random() < 0.1:
                # un swap au hasard sinon tout le monde converge trop vite
                i, j = random.sample(range(1, n), 2)
                v.append((i, j))
            V[k] = v
            X[k] = appliquer(X[k], v)
            # remettre la ville 1 au debut (c'est le meme cycle)
            d = X[k].index(1)
            X[k] = X[k][d:] + X[k][:d]

            if distance(X[k]) < distance(pbest[k]):
                pbest[k] = X[k].copy()
                if distance(pbest[k]) < distance(gbest):
                    gbest = pbest[k].copy()
        hist.append(distance(gbest))

    return gbest, distance(gbest), hist


# pour verifier : on teste toutes les permutations (7! = 5040 c'est rapide)
def force_brute():
    best_t, best = None, INF
    for p in permutations(villes[1:]):
        t = [1] + list(p)
        if distance(t) < best:
            best_t, best = t, distance(t)
    return best_t, best


t, opt = force_brute()
print("optimum :", t, opt)

t1, d1, h1 = recherche_taboue()
t2, d2, h2 = aco()
t3, d3, h3 = pso()
print("tabou :", t1, d1)
print("aco   :", t2, d2)
print("pso   :", t3, d3)

try:
    import matplotlib.pyplot as plt
    plt.plot(h1, label="tabou")
    plt.plot(h2, label="aco")
    plt.plot(h3, label="pso")
    plt.axhline(opt, color="gray", linestyle="--", label="optimum")
    plt.xlabel("iterations")
    plt.ylabel("distance")
    plt.legend()
    plt.show()
except ImportError:
    pass
