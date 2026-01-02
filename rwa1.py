import networkx as nx
import itertools
import io
import csv

# ==========================================
# DATA
# ==========================================

# K value for number of simulations
K = 100

# --- German Network (17 Nodes, 26 Links) ---
GERMAN_NET_CSV = """Norden,Bremen,120.4
Norden,Dortmund,233.2
Dortmund,Essen,34.1
Dortmund,Koeln,73.3
Dortmund,Hannover,186.7
Essen,Duesseldorf,28.9
Duesseldorf,Koeln,37.0
Koeln,Frankfurt,145.4
Frankfurt,Hannover,262.5
Frankfurt,Leipzig,293.9
Frankfurt,Nuernberg,189.9
Frankfurt,Mannheim,73.3
Mannheim,Karlsruhe,53.7
Karlsruhe,Stuttgart,60.6
Stuttgart,Nuernberg,163.7
Stuttgart,Ulm,73.8
Ulm,Muenchen,118.8
Muenchen,Nuernberg,148.6
Nuernberg,Leipzig,229.5
Leipzig,Berlin,151.4
Leipzig,Hannover,212.2
Hannover,Berlin,249.8
Berlin,Hamburg,254.6
Hamburg,Hannover,130.4
Hannover,Bremen,102.1
Bremen,Hamburg,99.8"""

# --- Network 1 (7 Nodes) ---
NETWORK_1_CSV = """1,2,640
1,7,640
1,3,300
2,3,700
3,4,640
7,6,640
4,6,300
4,5,640
6,5,300"""

# Traffic Matrix for Network 1 (OTU-4)
TRAFFIC_MATRIX_NET_1 = [
    [0, 4, 4, 6, 2, 2, 0],
    [4, 0, 3, 2, 2, 2, 0],
    [4, 3, 0, 4, 2, 0, 6],
    [6, 2, 4, 0, 3, 5, 0],
    [2, 2, 2, 3, 0, 5, 6],
    [2, 2, 0, 5, 5, 0, 8],
    [0, 0, 6, 0, 6, 8, 0],
]


# ==========================================
# ENGINE
# ==========================================


class MinWavelengthSolver:
    def __init__(self, name, csv_data, max_reach=2000):
        self.name = name
        self.max_reach = max_reach
        self.G = nx.Graph()
        self.demands = []
        self._load_topology(csv_data)
        self.nodes_list = sorted(list(self.G.nodes()))

    def _load_topology(self, csv_data):
        f = io.StringIO(csv_data)
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                u, v = row[0].strip(), row[1].strip()
                w = float(row[2].replace(',', '.'))
                self.G.add_edge(u, v, weight=w)

    def load_traffic_matrix(self, matrix):
        """Convert Matrix to List of Demands (1 unit = 1 demand)"""
        self.demands = []
        d_id = 1
        for r in range(len(self.nodes_list)):
            for c in range(len(self.nodes_list)):
                vol = matrix[r][c]
                if vol > 0:
                    src, dst = self.nodes_list[r], self.nodes_list[c]
                    for _ in range(vol):
                        self.demands.append(
                            {'id': d_id, 'src': src, 'dst': dst}
                        )
                        d_id += 1

    def load_full_mesh_traffic(self):
        """Create 1 demand for every node pair (All-to-All)"""
        self.demands = []
        d_id = 1
        for u in self.nodes_list:
            for v in self.nodes_list:
                if u != v:
                    self.demands.append({'id': d_id, 'src': u, 'dst': v})
                    d_id += 1

    def calculate_min_wavelengths(self, k=3):
        """
        Runs RWA 1 with 'Infinite' capacity to find the max index used.
        """
        print(f'\nComputing for: {self.name}...')
        print(f'Total Demands to route: {len(self.demands)}')

        # Infinite capacity simulation (set to 9999)
        max_capacity_sim = 9999
        spectrum_state = {
            tuple(sorted((u, v))): set() for u, v in self.G.edges()
        }

        global_max_lambda = 0
        blocked_reach = 0

        for demand in self.demands:
            src, dst = demand['src'], demand['dst']

            # 1. Yen's K-Shortest Paths
            try:
                k_paths = list(
                    itertools.islice(
                        nx.shortest_simple_paths(
                            self.G, src, dst, weight='weight'
                        ),
                        k,
                    )
                )
            except nx.NetworkXNoPath:
                blocked_reach += 1
                continue

            routed = False

            # 2. Iterate Paths
            for path in k_paths:
                # Check Reach
                dist = sum(
                    self.G[path[i]][path[i + 1]]['weight']
                    for i in range(len(path) - 1)
                )
                if dist > self.max_reach:
                    continue

                path_edges = [
                    tuple(sorted((path[i], path[i + 1])))
                    for i in range(len(path) - 1)
                ]

                # First Fit 
                found_w = -1
                for w in range(1, max_capacity_sim):
                    if all(
                        w not in spectrum_state[edge] for edge in path_edges
                    ):
                        found_w = w
                        break

                if found_w != -1:
                    # Allocate
                    for edge in path_edges:
                        spectrum_state[edge].add(found_w)

                    # Update global max
                    if found_w > global_max_lambda:
                        global_max_lambda = found_w

                    routed = True
                    break  # Move to next demand

            if not routed:
                blocked_reach += 1  # Blocked only due to reach constraints

        print(
            f'-> Demands Blocked (Reach > {self.max_reach}km): {blocked_reach}'
        )
        print(f'-> Minimum Wavelenghts Required: {global_max_lambda}')
        return global_max_lambda


# ==========================================
# 3. EXECUTION
# ==========================================

if __name__ == '__main__':
    print('=' * 64)
    print(f"\tRWA 1 (First Fit + Yen's K={K})")
    print('=' * 64)

    # --- NETWORK 1 ---
    net1 = MinWavelengthSolver('Network 1', NETWORK_1_CSV)
    net1.load_traffic_matrix(TRAFFIC_MATRIX_NET_1)
    wl_net1 = net1.calculate_min_wavelengths(k=K)

    # --- GERMAN NETWORK ---
    german = MinWavelengthSolver('German Network', GERMAN_NET_CSV)
    german.load_full_mesh_traffic()
    wl_german = german.calculate_min_wavelengths(k=K)

    print('\n' + '=' * 64)
    print('\tResults')
    print('=' * 64)
    print(f'Network 1 Minimum Lambda:      {wl_net1}')
    print(f'German Network Minimum Lambda: {wl_german}')
    print('=' * 64)
