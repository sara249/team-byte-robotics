import math
from typing import List

INF = 10**9


def edge_based_encoding_params(N: int):
    bits_per_city = math.ceil(math.log2(N))
    num_vars = N - 1
    total_qubits = bits_per_city * num_vars
    return bits_per_city, num_vars, total_qubits


def decode_bitstring(bitstring: str, bits_per_city: int, N: int) -> List[int]:
    tour = []
    for i in range(0, len(bitstring), bits_per_city):
        city = int(bitstring[i:i + bits_per_city], 2)
        tour.append(city)
    return tour


def tsp_cost_from_bitstring(
    bitstring: str,
    cost_matrix: List[List[int]],
    bits_per_city: int,
    penalty: int = 10**6
) -> int:
    N = len(cost_matrix)
    tour_vars = decode_bitstring(bitstring, bits_per_city, N)

    if any(v >= N for v in tour_vars):
        return penalty

    tour = [0] + tour_vars + [0]

    cost = 0
    visited = set()

    for i in range(len(tour) - 1):
        u, v = tour[i], tour[i + 1]
        cost += cost_matrix[u][v]
        if u != 0:
            visited.add(u)

    if len(visited) != N - 1:
        cost += penalty

    return cost
