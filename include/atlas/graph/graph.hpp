#pragma once

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace atlas::graph {

struct Edge {
    std::size_t source{0};
    std::size_t target{0};
    double weight{1.0};
};

class Graph {
public:
    explicit Graph(std::size_t vertices = 0, bool directed = true);

    std::size_t vertex_count() const noexcept { return vertex_count_; }
    std::size_t edge_count() const noexcept { return edges_.size(); }
    bool directed() const noexcept { return directed_; }

    void add_edge(std::size_t source, std::size_t target, double weight = 1.0);

    const std::vector<Edge>& edges() const noexcept { return edges_; }
    const std::vector<std::vector<std::pair<std::size_t, double>>>& adjacency() const noexcept {
        return adjacency_;
    }

private:
    std::size_t vertex_count_{0};
    bool directed_{true};
    std::vector<Edge> edges_;
    std::vector<std::vector<std::pair<std::size_t, double>>> adjacency_;
};

struct TraversalResult {
    std::vector<std::size_t> order;
    std::vector<long long> parents;
    std::vector<int> depths;
};

struct PathResult {
    std::vector<double> distances;
    std::vector<long long> predecessors;
    bool negative_cycle{false};

    std::vector<std::size_t> path_to(std::size_t target) const;
};

struct AllPairsShortestPaths {
    std::vector<std::vector<double>> distances;
    bool negative_cycle{false};
};

struct MinimumSpanningTree {
    std::vector<Edge> edges;
    double total_weight{0.0};
    bool connected{false};
};

TraversalResult breadth_first_search(const Graph& graph, std::size_t source);
TraversalResult depth_first_search(const Graph& graph, std::size_t source);

PathResult dijkstra(const Graph& graph, std::size_t source);
PathResult bellman_ford(const Graph& graph, std::size_t source);
AllPairsShortestPaths floyd_warshall(const Graph& graph);

std::optional<std::vector<std::size_t>> topological_sort(const Graph& graph);
bool has_cycle(const Graph& graph);

std::vector<std::vector<std::size_t>> weakly_connected_components(const Graph& graph);
MinimumSpanningTree minimum_spanning_tree(const Graph& graph);

}  // namespace atlas::graph
