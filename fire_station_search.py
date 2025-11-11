import math
import heapq
import time
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------
# 1. Problem instance (imaginary city)
# ---------------------------
nodes = [chr(ord('A') + i) for i in range(12)]

coords = {
    'A': (1.0, 1.0), 'B': (2.5, 1.2), 'C': (4.5, 0.8), 'D': (7.5, 1.5),
    'E': (1.2, 3.5), 'F': (3.8, 3.2), 'G': (6.0, 3.8), 'H': (8.5, 3.5),
    'I': (2.0, 6.0), 'J': (4.0, 6.5), 'K': (6.5, 6.2), 'L': (8.0, 7.5)
}

weights = {
    'A': 1.2, 'B': 0.8, 'C': 1.0, 'D': 0.9,
    'E': 1.5, 'F': 2.0, 'G': 0.7, 'H': 0.6,
    'I': 1.1, 'J': 1.3, 'K': 0.9, 'L': 0.5
}

k = 3  # number of stations

# ---------------------------
# 2. Distances (Euclidean)
# ---------------------------
def euclid(a, b):
    (x1, y1) = coords[a]
    (x2, y2) = coords[b]
    return math.hypot(x1 - x2, y1 - y2)

dist = {i: {} for i in nodes}
for i in nodes:
    for j in nodes:
        dist[i][j] = euclid(i, j)

# ---------------------------
# 3. Cost of a station set S
# ---------------------------
def cost_of_set(S):
    if len(S) == 0:
        return float('inf')
    total = 0.0
    for i in nodes:
        dmin = min(dist[i][s] for s in S)
        total += weights[i] * dmin
    return total

# ---------------------------
# 4. Global lower bound LB_total
# ---------------------------
LB_total = sum(weights[i] * min(dist[i][c] for c in nodes) for i in nodes)

# ---------------------------
# 5. Uniform Cost Search (UCS)
# ---------------------------
def uniform_cost_search(k):
    start_time = time.time()
    frontier = []  # heap of (g_cost, frozenset)
    best_cost = {}
    nodes_expanded = 0
    max_frontier = 0

    for n in nodes:
        S = frozenset([n])
        g = cost_of_set(S)
        heapq.heappush(frontier, (g, S))
        best_cost[S] = g

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        g, S = heapq.heappop(frontier)
        nodes_expanded += 1

        if g > best_cost.get(S, float('inf')) + 1e-12:
            continue

        if len(S) == k:
            elapsed = time.time() - start_time
            return {'solution': S, 'cost': g, 'nodes_expanded': nodes_expanded,
                    'max_frontier': max_frontier, 'time': elapsed}

        for c in set(nodes) - S:
            S2 = frozenset(S | {c})
            g2 = cost_of_set(S2)
            if g2 + 1e-12 < best_cost.get(S2, float('inf')):
                best_cost[S2] = g2
                heapq.heappush(frontier, (g2, S2))

    return None

# ---------------------------
# 6. A* Search
# ---------------------------
def heuristic(S, gS):
    h = LB_total - gS
    return max(0.0, h)

def a_star_search(k):
    start_time = time.time()
    frontier = []  # heap of (f, g, S)
    best_g = {}
    nodes_expanded = 0
    max_frontier = 0

    for n in nodes:
        S = frozenset([n])
        g = cost_of_set(S)
        h = heuristic(S, g)
        f = g + h
        heapq.heappush(frontier, (f, g, S))
        best_g[S] = g

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        f, g, S = heapq.heappop(frontier)

        if g > best_g.get(S, float('inf')) + 1e-12:
            continue

        nodes_expanded += 1

        if len(S) == k:
            elapsed = time.time() - start_time
            return {'solution': S, 'cost': g, 'nodes_expanded': nodes_expanded,
                    'max_frontier': max_frontier, 'time': elapsed}

        for c in set(nodes) - S:
            S2 = frozenset(S | {c})
            g2 = cost_of_set(S2)
            if g2 + 1e-12 < best_g.get(S2, float('inf')):
                best_g[S2] = g2
                h2 = heuristic(S2, g2)
                f2 = g2 + h2
                heapq.heappush(frontier, (f2, g2, S2))

    return None

# ---------------------------
# 7. Run and report
# ---------------------------
def run_and_report(k_value):
    global k
    k = k_value
    ucs = uniform_cost_search(k)
    astar = a_star_search(k)
    rows = [
        {'algorithm': 'UCS', 'solution': sorted(list(ucs['solution'])), 'cost': ucs['cost'],
         'nodes_expanded': ucs['nodes_expanded'], 'max_frontier': ucs['max_frontier'], 'time_s': ucs['time']},
        {'algorithm': 'A*', 'solution': sorted(list(astar['solution'])), 'cost': astar['cost'],
         'nodes_expanded': astar['nodes_expanded'], 'max_frontier': astar['max_frontier'], 'time_s': astar['time']}
    ]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return ucs, astar

# ---------------------------
# 8. Visualization
# ---------------------------
def plot_solution(sol_set, title):
    S = list(sol_set)
    xs = [coords[n][0] for n in nodes]
    ys = [coords[n][1] for n in nodes]
    sizes = [weights[n]*80 for n in nodes]

    plt.figure(figsize=(8,6))
    plt.scatter(xs, ys, s=sizes, alpha=0.7)
    for n in nodes:
        plt.text(coords[n][0]+0.08, coords[n][1]+0.08, n)

    # draw lines to nearest station
    for n in nodes:
        nearest = min(S, key=lambda s: dist[n][s])
        plt.plot([coords[n][0], coords[nearest][0]], [coords[n][1], coords[nearest][1]],
                 linestyle='--', linewidth=0.8)

    # highlight stations
    plt.scatter([coords[s][0] for s in S], [coords[s][1] for s in S], marker='s', s=200,
                edgecolor='k', label='Stations')

    plt.title(title)
    plt.xlabel('X'); plt.ylabel('Y')
    plt.grid(True)
    plt.legend()
    plt.show()

# ---------------------------
# 9. Main
# ---------------------------
if __name__ == "__main__":
    print("LB_total (global lower bound):", LB_total)
    ucs, astar = run_and_report(k)
    print("--- UCS solution:", ucs['solution'], "cost=", ucs['cost'])
    print("--- A* solution:", astar['solution'], "cost=", astar['cost'])
    plot_solution(astar['solution'], f"Imaginary city - chosen fire stations (k={k})")

