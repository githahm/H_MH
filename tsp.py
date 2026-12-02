"""
Problème du Voyageur de Commerce (TSP) résolu par trois métaheuristiques :
    1. Recherche Tabou
    2. Colonie de Fourmis (ACO - Ant Colony Optimization)
    3. Essaim Particulaire (PSO - Particle Swarm Optimization, version discrète)

FORMULATION :
On dispose de 8 villes reliées par des routes (graphe non complet, même
instance que ex3.py). On cherche un cycle hamiltonien (on visite chaque ville
une seule fois puis on revient au départ) de longueur minimale.
Une route inexistante entre deux villes rend le tour invalide (coût infini).

CODAGE :
Une solution est une permutation des villes, ex : [1, 2, 3, 4, 5, 6, 7, 8].
La ville 1 est fixée comme ville de départ.
"""

import random
import math
from itertools import permutations

# --- 1. DONNÉES DU PROBLÈME ---
distances = {
    (1, 2): 14, (1, 3): 15, (1, 8): 17,
    (2, 3): 13, (2, 4): 14, (2, 5): 20, (2, 8): 21,
    (3, 4): 11, (3, 5): 21, (3, 6): 17, (3, 7): 9, (3, 8): 9,
    (4, 5): 11, (4, 6): 10, (4, 7): 8, (4, 8): 20,
    (5, 6): 15, (5, 7): 18,
    (6, 7): 9,
    (7, 8): 13
}

villes = [1, 2, 3, 4, 5, 6, 7, 8]
n = len(villes)

cout = {}
for (a, b), d in distances.items():
    cout[a, b] = d
    cout[b, a] = d


def longueur(tour):
    """Longueur totale du cycle (infini si une route n'existe pas)."""
    total = 0
    for i in range(len(tour)):
        a, b = tour[i], tour[(i + 1) % len(tour)]
        if (a, b) not in cout:
            return float("inf")
        total += cout[a, b]
    return total


def tour_aleatoire_valide():
    """Construit un tour aléatoire valide (on réessaie jusqu'à en trouver un)."""
    while True:
        reste = villes[1:]
        random.shuffle(reste)
        tour = [1] + reste
        if longueur(tour) < float("inf"):
            return tour


# --- 2. RECHERCHE TABOU ---

def voisins_2opt(tour):
    """Voisinage 2-opt : on inverse un segment du tour (la ville 1 reste fixe).
    Renvoie une liste de (voisin, mouvement)."""
    result = []
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            v = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
            if longueur(v) < float("inf"):
                result.append((v, (i, j)))
    return result


def recherche_tabou(iterations=100, taille_tabou=7):
    actuelle = tour_aleatoire_valide()
    meilleure = actuelle[:]
    liste_tabou = []
    historique = []

    for _ in range(iterations):
        candidats = voisins_2opt(actuelle)
        candidats.sort(key=lambda c: longueur(c[0]))
        choisi = None
        for v, mouvement in candidats:
            # Critère d'aspiration : un mouvement tabou est accepté s'il bat la meilleure
            if mouvement not in liste_tabou or longueur(v) < longueur(meilleure):
                choisi = (v, mouvement)
                break
        if choisi is None:
            break

        actuelle, mouvement = choisi
        liste_tabou.append(mouvement)
        if len(liste_tabou) > taille_tabou:
            liste_tabou.pop(0)

        if longueur(actuelle) < longueur(meilleure):
            meilleure = actuelle[:]
        historique.append(longueur(meilleure))

    return meilleure, longueur(meilleure), historique


# --- 3. COLONIE DE FOURMIS (ACO) ---

def colonie_fourmis(nb_fourmis=20, iterations=100, alpha=1.0, beta=2.0,
                    evaporation=0.5, Q=100):
    """
    alpha : importance de la phéromone
    beta  : importance de la visibilité (1 / distance)
    evaporation : taux d'évaporation rho
    Q : quantité de phéromone déposée par une fourmi
    """
    pheromone = {arc: 1.0 for arc in cout}
    meilleure, meilleure_long = None, float("inf")
    historique = []

    for _ in range(iterations):
        tours = []
        for _ in range(nb_fourmis):
            tour = [1]
            non_visitees = set(villes[1:])
            while non_visitees:
                courante = tour[-1]
                # On ne peut aller que vers une ville reliée par une route
                possibles = [v for v in non_visitees if (courante, v) in cout]
                if not possibles:
                    break  # fourmi bloquée
                poids = [(pheromone[courante, v] ** alpha) *
                         ((1.0 / cout[courante, v]) ** beta) for v in possibles]
                # Choix probabiliste (roulette)
                suivante = random.choices(possibles, weights=poids)[0]
                tour.append(suivante)
                non_visitees.remove(suivante)

            L = longueur(tour) if len(tour) == n else float("inf")
            if L < float("inf"):
                tours.append((tour, L))
                if L < meilleure_long:
                    meilleure, meilleure_long = tour[:], L

        # Évaporation
        for arc in pheromone:
            pheromone[arc] *= (1 - evaporation)
        # Dépôt de phéromone par chaque fourmi ayant trouvé un tour valide
        for tour, L in tours:
            for i in range(n):
                a, b = tour[i], tour[(i + 1) % n]
                pheromone[a, b] += Q / L
                pheromone[b, a] += Q / L

        historique.append(meilleure_long)

    return meilleure, meilleure_long, historique


# --- 4. ESSAIM PARTICULAIRE (PSO DISCRET) ---
# Pour une permutation, la "vitesse" est une suite d'échanges (swaps).
#   - position - position'  = suite de swaps qui transforme position' en position
#   - c * vitesse           = on garde chaque swap avec une probabilité c
#   - position + vitesse    = on applique les swaps à la position

def difference(cible, source):
    """Suite de swaps qui transforme source en cible."""
    s = source[:]
    swaps = []
    for i in range(n):
        if s[i] != cible[i]:
            j = s.index(cible[i])
            swaps.append((i, j))
            s[i], s[j] = s[j], s[i]
    return swaps


def appliquer(position, vitesse):
    p = position[:]
    for i, j in vitesse:
        p[i], p[j] = p[j], p[i]
    return p


def essaim_particulaire(nb_particules=30, iterations=100, w=0.5, c1=0.7, c2=0.9):
    """
    w  : inertie (probabilité de garder un swap de l'ancienne vitesse)
    c1 : coefficient cognitif (attirance vers la meilleure position personnelle)
    c2 : coefficient social   (attirance vers la meilleure position globale)
    """
    positions = [tour_aleatoire_valide() for _ in range(nb_particules)]
    vitesses = [[] for _ in range(nb_particules)]
    pbest = [p[:] for p in positions]
    gbest = min(pbest, key=longueur)[:]
    historique = []

    for _ in range(iterations):
        for k in range(nb_particules):
            v = [s for s in vitesses[k] if random.random() < w]
            v += [s for s in difference(pbest[k], positions[k]) if random.random() < c1]
            v += [s for s in difference(gbest, positions[k]) if random.random() < c2]
            # Petite perturbation aléatoire pour garder de la diversité
            if random.random() < 0.1:
                i, j = random.sample(range(1, n), 2)
                v.append((i, j))

            vitesses[k] = v
            positions[k] = appliquer(positions[k], v)
            # On garde la ville 1 en tête (même cycle, juste décalé)
            d = positions[k].index(1)
            positions[k] = positions[k][d:] + positions[k][:d]

            if longueur(positions[k]) < longueur(pbest[k]):
                pbest[k] = positions[k][:]
                if longueur(pbest[k]) < longueur(gbest):
                    gbest = pbest[k][:]

        historique.append(longueur(gbest))

    return gbest, longueur(gbest), historique


# --- 5. SOLUTION EXACTE (pour vérifier) ---

def force_brute():
    meilleure, meilleure_long = None, float("inf")
    for perm in permutations(villes[1:]):
        tour = [1] + list(perm)
        L = longueur(tour)
        if L < meilleure_long:
            meilleure, meilleure_long = tour, L
    return meilleure, meilleure_long


# --- 6. EXÉCUTION ET COMPARAISON ---

def afficher(tour):
    return " -> ".join(map(str, tour + [tour[0]]))


if __name__ == "__main__":
    opt_tour, opt = force_brute()
    print(f"Optimum exact (force brute) : {opt}  |  {afficher(opt_tour)}\n")

    resultats = {
        "Recherche Tabou": recherche_tabou(),
        "Colonie de fourmis (ACO)": colonie_fourmis(),
        "Essaim particulaire (PSO)": essaim_particulaire(),
    }

    for nom, (tour, L, _) in resultats.items():
        statut = "optimal" if L == opt else f"écart {L - opt}"
        print(f"{nom:28s}: {L}  ({statut})  |  {afficher(tour)}")

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        for nom, (_, _, hist) in resultats.items():
            plt.plot(hist, linewidth=2, label=nom)
        plt.axhline(opt, color="gray", linestyle="--", label="Optimum")
        plt.title("TSP : convergence des métaheuristiques")
        plt.xlabel("Itérations")
        plt.ylabel("Longueur du meilleur tour")
        plt.legend()
        plt.grid(True)
        plt.savefig("tsp_convergence.png")
        plt.show()
    except ImportError:
        print("\n[INFO] matplotlib n'est pas installé, le graphique n'a pas pu être généré.")
