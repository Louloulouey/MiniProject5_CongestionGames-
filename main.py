import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


class TrafficNetwork:
    def __init__(self, total_drivers, start_node, end_node):
        self.G = nx.DiGraph()
        self.total_drivers = total_drivers
        self.start = start_node
        self.end = end_node
        self.paths = []

    def add_road(self, u, v, latency_func, label):
        self.G.add_edge(u, v, latency_fn=latency_func, flow=0, label=label)

    def _get_path_latency(self, path, current_flows):
        cost = 0
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge_flow = current_flows[(u, v)]
            cost += self.G[u][v]['latency_fn'](edge_flow)
        return cost

    def _update_edge_flows_from_paths(self, path_flow_distribution):
        edge_flows = {e: 0.0 for e in self.G.edges}
        for i, path in enumerate(self.paths):
            flow_on_path = path_flow_distribution[i]
            for j in range(len(path) - 1):
                u, v = path[j], path[j + 1]
                edge_flows[(u, v)] += flow_on_path
        return edge_flows

    def find_paths(self):
        self.paths = list(nx.all_simple_paths(self.G, self.start, self.end))
        print(f"Network found {len(self.paths)} possible paths from {self.start} to {self.end}.")

    def simulate_nash_equilibrium(self, steps=100, learning_rate=0.1):
        num_paths = len(self.paths)
        path_flows = np.array([self.total_drivers / num_paths] * num_paths)

        history = []

        for step in range(steps):
            edge_flows = self._update_edge_flows_from_paths(path_flows)

            path_costs = np.array([self._get_path_latency(p, edge_flows) for p in self.paths])

            total_system_cost = sum(path_flows[i] * path_costs[i] for i in range(num_paths))
            history.append(total_system_cost)

            min_cost_idx = np.argmin(path_costs)

            for i in range(num_paths):
                if i != min_cost_idx and path_flows[i] > 0:
                    cost_diff = path_costs[i] - path_costs[min_cost_idx]
                    if cost_diff > 0:
                        shift = learning_rate * path_flows[i] * (cost_diff / path_costs[i])
                        shift = min(shift, path_flows[i])

                        path_flows[i] -= shift
                        path_flows[min_cost_idx] += shift

        self.nash_flows = path_flows
        self.nash_total_cost = history[-1]
        print(f"Converged Nash Total Cost: {self.nash_total_cost:.2f}")
        return path_flows, history

    def solve_social_optimum(self):
        num_paths = len(self.paths)

        def objective(flows):
            edge_flows = self._update_edge_flows_from_paths(flows)
            total_cost = 0
            for (u, v), f in edge_flows.items():
                latency = self.G[u][v]['latency_fn'](f)
                total_cost += f * latency
            return total_cost

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - self.total_drivers})
        bounds = [(0, self.total_drivers) for _ in range(num_paths)]

        initial_guess = [self.total_drivers / num_paths] * num_paths

        result = minimize(objective, initial_guess, method='SLSQP', bounds=bounds, constraints=constraints)

        self.social_cost = result.fun
        print(f"Calculated Social Optimal Cost: {self.social_cost:.2f}")
        return result.x

    def report(self):
        poa = self.nash_total_cost / self.social_cost
        print("\n" + "=" * 40)
        print(f"FINAL REPORT (N={self.total_drivers})")
        print("=" * 40)
        print(f"Nash Equilibrium Cost (Selfish): {self.nash_total_cost:.2f}")
        print(f"Social Optimum Cost (Planned):   {self.social_cost:.2f}")
        print("-" * 20)
        print(f"PRICE OF ANARCHY (PoA): {poa:.4f}")

        if poa > 1:
            print(f"Result: The selfish system is {((poa - 1) * 100):.1f}% less efficient than optimal.")
        else:
            print("Result: Selfishness resulted in optimal efficiency!")
        print("=" * 40)

    def draw_network(self, current_flows=None):
        plt.figure(figsize=(10, 6))

        pos = {
            self.start: (0, 0.5),
            self.end: (2, 0.5),
            '1': (1, 1),
            '2': (1, 0)
        }

        if not all(n in pos for n in self.G.nodes):
            pos = nx.spring_layout(self.G)

        nx.draw_networkx_nodes(self.G, pos, node_size=700, node_color='lightblue')
        nx.draw_networkx_labels(self.G, pos, font_size=12, font_weight='bold')

        if current_flows is not None:
            widths = []
            colors = []

            edge_flows_map = self._update_edge_flows_from_paths(current_flows)

            for u, v in self.G.edges:
                flow = edge_flows_map.get((u, v), 0)
                widths.append(1 + (flow / self.total_drivers) * 5)
                if flow > 1:
                    colors.append('red')
                else:
                    colors.append('gray')

            nx.draw_networkx_edges(self.G, pos, width=widths, edge_color=colors,
                                   arrowstyle='-|>', arrowsize=20)
        else:
            nx.draw_networkx_edges(self.G, pos, width=2, edge_color='gray',
                                   arrowstyle='-|>', arrowsize=20)

        edge_labels = nx.get_edge_attributes(self.G, 'label')
        nx.draw_networkx_edge_labels(self.G, pos, edge_labels=edge_labels, font_size=10)

        plt.title("Road Network Topology")
        plt.axis('off')
        plt.show()


cars = 4000
bridge = 45

net = TrafficNetwork(total_drivers=cars, start_node='D', end_node='F')

net.add_road('D', '1', lambda x: x / 100, label="Main (x)")
net.add_road('1', 'F', lambda x: bridge, label=f"Bridge ({bridge})")

net.add_road('D', '2', lambda x: bridge, label=f"Bridge ({bridge})")
net.add_road('2', 'F', lambda x: x / 100, label="Main (x)")

net.add_road('1', '2', lambda x: 0, label="Shortcut (0)")

net.find_paths()
nash_flows, history = net.simulate_nash_equilibrium(steps=600, learning_rate=0.1)
optimal_flows = net.solve_social_optimum()
net.report()

net.find_paths()

net.draw_network()

plt.figure(figsize=(10, 6))
plt.plot(history, label='Total System Cost (Nash Simulation)')
plt.axhline(y=net.social_cost, color='r', linestyle='--', label='Social Optimum')
plt.title('Convergence of Selfish Choices to Equilibrium')
plt.xlabel('Simulation Steps')
plt.ylabel('Total Travel Time')
plt.legend()
plt.grid(True)
plt.show()