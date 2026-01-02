import networkx as nx
import itertools
from collections import defaultdict

# --- Configuration Constants ---
EDGES = [
    ('1', '2', 500),
    ('1', '7', 500),
    ('1', '3', 300),
    ('2', '3', 700),
    ('3', '4', 500),
    ('7', '6', 500),
    ('4', '6', 300),
    ('4', '5', 500),
    ('6', '5', 300),
]

# Traffic Matrix in OTU-4 units (Row=Src, Col=Dst)
# Indices correspond to nodes 1 through 7
TRAFFIC_MATRIX = [
    [0, 4, 4, 6, 2, 2, 0],
    [4, 0, 3, 2, 2, 2, 0],
    [4, 3, 0, 4, 2, 0, 6],
    [6, 2, 4, 0, 3, 5, 0],
    [2, 2, 2, 3, 0, 5, 6],
    [2, 2, 0, 5, 5, 0, 8],
    [0, 0, 6, 0, 6, 8, 0],
]

MAX_REACH_KM = 2000
UNAVAILABILITY_PER_KM = 1.0e-6


class OpticalNetworkCoursework:
    def __init__(self):
        self.G = nx.Graph()
        self.nodes = sorted([str(i + 1) for i in range(7)])

        for u, v, w in EDGES:
            self.G.add_edge(u, v, weight=w, traffic_otu4=0)

        self.demands = self._generate_demand_list()

    def _generate_demand_list(self):
        """Flattens the matrix into individual OTU-4 demands."""
        demands = []
        d_id = 0
        for r in range(len(self.nodes)):
            for c in range(len(self.nodes)):
                vol = TRAFFIC_MATRIX[r][c]
                if vol > 0:
                    src, dst = self.nodes[r], self.nodes[c]
                    # Create one entry per OTU-4 unit
                    for _ in range(vol):
                        demands.append({'id': d_id, 'src': src, 'dst': dst})
                        d_id += 1
        return demands

    def get_path_cost(self, path):
        """Calculates total distance of a path."""
        return sum(
            self.G[path[i]][path[i + 1]]['weight'] for i in range(len(path) - 1)
        )

    def _solve_tie_breaker(self, candidates):
        """
        1. Min Distance
        2. Min Hops
        3. Load Balancing
        """

        def sort_key(p):
            dist = self.get_path_cost(p)
            hops = len(p)

            path_loads = []
            for i in range(len(p) - 1):
                u, v = p[i], p[i + 1]
                current_load = self.G[u][v]['traffic_otu4']
                path_loads.append(
                    current_load + 1
                )  # +1 for this potential demand

            max_load = max(path_loads) if path_loads else 0
            return (dist, hops, max_load)

        return min(candidates, key=sort_key)

    def task_a1_routing(self):
        print(f'\n{"=" * 20} TASK A.1: ROUTING {"=" * 20}')
        routes = {}  # demand_id -> path_list

        # Process demands sequentially as defined by the matrix.
        for d in self.demands:
            src, dst = d['src'], d['dst']

            k_gen = nx.shortest_simple_paths(self.G, src, dst, weight='weight')

            candidates = list(itertools.islice(k_gen, 20))

            # Filter by Reach
            valid_candidates = [
                p for p in candidates if self.get_path_cost(p) <= MAX_REACH_KM
            ]

            if not valid_candidates:
                print(f'Blocking: No path within reach for {src}->{dst}')
                continue

            best_path = self._solve_tie_breaker(valid_candidates)
            routes[d['id']] = best_path

            for i in range(len(best_path) - 1):
                u, v = best_path[i], best_path[i + 1]
                self.G[u][v]['traffic_otu4'] += 1

        print(f'{"Link":<10} | {"Dist(km)":<10} | {"Traffic (OTU-4)"}')
        print('-' * 40)
        sorted_edges = sorted(
            self.G.edges(data=True), key=lambda x: (x[0], x[1])
        )
        for u, v, data in sorted_edges:
            print(f'{u}-{v:<5} | {data["weight"]:<10} | {data["traffic_otu4"]}')

        return routes

    def task_a2_rwa(self, routes):
        print(f'\n{"=" * 20} TASK A.2: RWA COMPARISON {"=" * 20}')

        # Nodes = Demand IDs, Edges = Shared physical link
        conflict_graph = nx.Graph()
        conflict_graph.add_nodes_from(routes.keys())

        demand_ids = list(routes.keys())
        for i in range(len(demand_ids)):
            for j in range(i + 1, len(demand_ids)):
                id1, id2 = demand_ids[i], demand_ids[j]
                edges1 = set(
                    tuple(sorted((routes[id1][k], routes[id1][k + 1])))
                    for k in range(len(routes[id1]) - 1)
                )
                edges2 = set(
                    tuple(sorted((routes[id2][k], routes[id2][k + 1])))
                    for k in range(len(routes[id2]) - 1)
                )
                if not edges1.isdisjoint(edges2):
                    conflict_graph.add_edge(id1, id2)

        # First Fit
        sorted_demands = sorted(
            demand_ids, key=lambda x: self.get_path_cost(routes[x])
        )

        ff_assignment = {}
        max_ff_wave = 0

        for d_id in sorted_demands:
            neighbor_colors = {
                ff_assignment[n]
                for n in conflict_graph.neighbors(d_id)
                if n in ff_assignment
            }
            wave = 0
            while wave in neighbor_colors:
                wave += 1
            ff_assignment[d_id] = wave
            max_ff_wave = max(max_ff_wave, wave)

        # Graph Coloring
        coloring_map = nx.coloring.greedy_color(
            conflict_graph, strategy='largest_first'
        )
        max_color_wave = max(coloring_map.values())

        print(f'Total Demands: {len(routes)}')
        print(f'First Fit: {max_ff_wave + 1} wavelengths')
        print(f'Graph Coloring: {max_color_wave + 1} wavelengths')

    def task_b_node_arch(self):
        print(f'\n{"=" * 20} TASK B: TRANSPONDERS {"=" * 20}')
        print(f'{"Node":<5} | {"Tx/Rx Pairs"}')
        print('-' * 25)
        total = 0
        for i, node in enumerate(self.nodes):
            out_t = sum(TRAFFIC_MATRIX[i])
            in_t = sum(row[i] for row in TRAFFIC_MATRIX)
            print(f'{node:<5} | {out_t + in_t}')
            total += out_t + in_t
        print(f'Total Network Transponders: {total}')

    def task_c_protection(self):
        print(f'\n{"=" * 20} TASK C: 1+1 PROTECTION {"=" * 20}')
        protected_routes = {}
        blocked = 0

        for d in self.demands:
            src, dst = d['src'], d['dst']
            try:
                p1 = nx.shortest_path(self.G, src, dst, weight='weight')

                G_temp = self.G.copy()
                for i in range(len(p1) - 1):
                    G_temp.remove_edge(p1[i], p1[i + 1])

                try:
                    p2 = nx.shortest_path(G_temp, src, dst, weight='weight')

                    if (
                        self.get_path_cost(p1) <= MAX_REACH_KM
                        and self.get_path_cost(p2) <= MAX_REACH_KM
                    ):
                        protected_routes[d['id']] = (p1, p2)
                    else:
                        blocked += 1
                except nx.NetworkXNoPath:
                    blocked += 1
            except nx.NetworkXNoPath:
                blocked += 1

        print(f'Demands Routed with Protection: {len(protected_routes)}')
        print(f'Demands Blocked: {blocked}')

        prot_conflict = nx.Graph()
        prot_conflict.add_nodes_from(protected_routes.keys())
        p_ids = list(protected_routes.keys())

        for i in range(len(p_ids)):
            for j in range(i + 1, len(p_ids)):
                id1, id2 = p_ids[i], p_ids[j]

                edges1 = set()
                for p in protected_routes[id1]:
                    edges1.update(
                        tuple(sorted((p[k], p[k + 1])))
                        for k in range(len(p) - 1)
                    )

                edges2 = set()
                for p in protected_routes[id2]:
                    edges2.update(
                        tuple(sorted((p[k], p[k + 1])))
                        for k in range(len(p) - 1)
                    )

                if not edges1.isdisjoint(edges2):
                    prot_conflict.add_edge(id1, id2)

        coloring = nx.coloring.greedy_color(
            prot_conflict, strategy='largest_first'
        )
        max_lambda = max(coloring.values()) + 1 if coloring else 0
        print(f'Wavelengths Required (1+1): {max_lambda}')

        return protected_routes

    def task_d_availability(self, routes_a, routes_c):
        print(f'\n{"=" * 20} TASK D: AVAILABILITY {"=" * 20}')

        longest_path_a = max(
            routes_a.values(), key=lambda p: self.get_path_cost(p)
        )
        len_a = self.get_path_cost(longest_path_a)
        u_a = len_a * UNAVAILABILITY_PER_KM
        avail_a = 1 - u_a

        print(
            f'A (Unprotected): Longest Path {longest_path_a} ({len_a} km)'
        )
        print(f'Unavailability: {u_a:.6f}')
        print(f'Availability: {avail_a:.7f} ({avail_a * 100:.5f}%)')

        longest_p_id = max(
            routes_c.keys(), key=lambda x: self.get_path_cost(routes_c[x][0])
        )
        work, back = routes_c[longest_p_id]
        len_w = self.get_path_cost(work)
        len_b = self.get_path_cost(back)

        u_w = len_w * UNAVAILABILITY_PER_KM
        u_b = len_b * UNAVAILABILITY_PER_KM
        u_c = u_w * u_b
        avail_c = 1 - u_c

        print(
            f'\nC (Protected): Longest Work Path {work} ({len_w} km)'
        )
        print(f'Backup Path {back} ({len_b} km)')
        print(f'Unavailability (Product): {u_c:.9f}')
        print(f'Availability: {avail_c:.9f} ({avail_c * 100:.7f}%)')
        print(f'Improvement Factor: {u_a / u_c:.2f}x')


if __name__ == '__main__':
    solver = OpticalNetworkCoursework()
    routes_a = solver.task_a1_routing()
    solver.task_a2_rwa(routes_a)
    solver.task_b_node_arch()
    routes_c = solver.task_c_protection()
    solver.task_d_availability(routes_a, routes_c)
