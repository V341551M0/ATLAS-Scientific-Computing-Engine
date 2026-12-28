#include "atlas/graph/graph.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::graph {

namespace {

using Adjacency = std::vector<std::vector<std::pair<std::size_t, double>>>;

void require_source(const Graph& graph, std::size_t source, const char* context) {
    if (source >= graph.vertex_count()) {
        throw core::AtlasError(core::ErrorCode::out_of_range, "source vertex is out of range",
                               context);
    }
}

class UnionFind {
public:
    explicit UnionFind(std::size_t size) : parent_(size), rank_(size, 0) {
        for (std::size_t i = 0; i < size; ++i) {
            parent_[i] = i;
        }
    }

    std::size_t find(std::size_t node) {
        if (parent_[node] != node) {
            parent_[node] = find(parent_[node]);
        }
        return parent_[node];
    }

    bool unite(std::size_t first, std::size_t second) {
        first = find(first);
        second = find(second);
        if (first == second) {
            return false;
        }
        if (rank_[first] < rank_[second]) {
            std::swap(first, second);
        }
        parent_[second] = first;
        if (rank_[first] == rank_[second]) {
            ++rank_[first];
        }
        return true;
    }

private:
    std::vector<std::size_t> parent_;
    std::vector<int> rank_;
};

}  // namespace

Graph::Graph(std::size_t vertices, bool directed)
    : vertex_count_(vertices), directed_(directed), adjacency_(vertices) {}

void Graph::add_edge(std::size_t source, std::size_t target, double weight) {
    if (source >= vertex_count_ || target >= vertex_count_) {
        throw core::AtlasError(core::ErrorCode::out_of_range, "edge endpoints are out of range",
                               "Graph::add_edge");
    }
    if (!std::isfinite(weight)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument, "edge weight must be finite",
                               "Graph::add_edge");
    }
    edges_.push_back({source, target, weight});
    adjacency_[source].emplace_back(target, weight);
    if (!directed_) {
        adjacency_[target].emplace_back(source, weight);
    }
}

std::vector<std::size_t> PathResult::path_to(std::size_t target) const {
    if (target >= distances.size()) {
        throw core::AtlasError(core::ErrorCode::out_of_range, "target vertex is out of range",
                               "PathResult::path_to");
    }
    if (negative_cycle) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "shortest path is undefined with a reachable negative cycle",
                               "PathResult::path_to");
    }
    if (!std::isfinite(distances[target])) {
        return {};
    }
    std::vector<std::size_t> path;
    long long current = static_cast<long long>(target);
    const std::size_t limit = distances.size() + 1;
    while (current != -1) {
        if (path.size() > limit) {
            throw core::AtlasError(core::ErrorCode::internal_error,
                                   "predecessor chain contains a cycle", "PathResult::path_to");
        }
        path.push_back(static_cast<std::size_t>(current));
        current = predecessors[static_cast<std::size_t>(current)];
    }
    std::reverse(path.begin(), path.end());
    return path;
}

TraversalResult breadth_first_search(const Graph& graph, std::size_t source) {
    require_source(graph, source, "breadth_first_search");
    const auto count = graph.vertex_count();
    TraversalResult result;
    result.parents.assign(count, -1);
    result.depths.assign(count, -1);
    std::queue<std::size_t> queue;
    result.depths[source] = 0;
    queue.push(source);
    while (!queue.empty()) {
        const std::size_t vertex = queue.front();
        queue.pop();
        result.order.push_back(vertex);
        for (const auto& [neighbor, weight] : graph.adjacency()[vertex]) {
            static_cast<void>(weight);
            if (result.depths[neighbor] == -1) {
                result.depths[neighbor] = result.depths[vertex] + 1;
                result.parents[neighbor] = static_cast<long long>(vertex);
                queue.push(neighbor);
            }
        }
    }
    return result;
}

TraversalResult depth_first_search(const Graph& graph, std::size_t source) {
    require_source(graph, source, "depth_first_search");
    const auto count = graph.vertex_count();
    TraversalResult result;
    result.parents.assign(count, -1);
    result.depths.assign(count, -1);
    std::vector<bool> visited(count, false);
    std::vector<std::size_t> stack;
    visited[source] = true;
    result.depths[source] = 0;
    stack.push_back(source);
    while (!stack.empty()) {
        const std::size_t vertex = stack.back();
        stack.pop_back();
        result.order.push_back(vertex);
        const auto& neighbors = graph.adjacency()[vertex];
        for (auto iterator = neighbors.rbegin(); iterator != neighbors.rend(); ++iterator) {
            const std::size_t neighbor = iterator->first;
            if (!visited[neighbor]) {
                visited[neighbor] = true;
                result.parents[neighbor] = static_cast<long long>(vertex);
                result.depths[neighbor] = result.depths[vertex] + 1;
                stack.push_back(neighbor);
            }
        }
    }
    return result;
}

PathResult dijkstra(const Graph& graph, std::size_t source) {
    require_source(graph, source, "dijkstra");
    for (const Edge& edge : graph.edges()) {
        if (edge.weight < 0.0) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "Dijkstra requires non-negative edge weights", "dijkstra");
        }
    }
    const double infinity = std::numeric_limits<double>::infinity();
    const auto count = graph.vertex_count();
    PathResult result;
    result.distances.assign(count, infinity);
    result.predecessors.assign(count, -1);
    using QueueEntry = std::pair<double, std::size_t>;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> queue;
    result.distances[source] = 0.0;
    queue.emplace(0.0, source);
    while (!queue.empty()) {
        const auto [distance, vertex] = queue.top();
        queue.pop();
        if (distance > result.distances[vertex]) {
            continue;
        }
        for (const auto& [neighbor, weight] : graph.adjacency()[vertex]) {
            const double candidate = distance + weight;
            if (candidate < result.distances[neighbor]) {
                result.distances[neighbor] = candidate;
                result.predecessors[neighbor] = static_cast<long long>(vertex);
                queue.emplace(candidate, neighbor);
            }
        }
    }
    return result;
}

PathResult bellman_ford(const Graph& graph, std::size_t source) {
    require_source(graph, source, "bellman_ford");
    const double infinity = std::numeric_limits<double>::infinity();
    const auto count = graph.vertex_count();
    PathResult result;
    result.distances.assign(count, infinity);
    result.predecessors.assign(count, -1);
    result.distances[source] = 0.0;
    for (std::size_t iteration = 1; iteration < count; ++iteration) {
        bool changed = false;
        for (std::size_t vertex = 0; vertex < count; ++vertex) {
            if (!std::isfinite(result.distances[vertex])) {
                continue;
            }
            for (const auto& [neighbor, weight] : graph.adjacency()[vertex]) {
                const double candidate = result.distances[vertex] + weight;
                if (candidate < result.distances[neighbor] - 1e-12) {
                    result.distances[neighbor] = candidate;
                    result.predecessors[neighbor] = static_cast<long long>(vertex);
                    changed = true;
                }
            }
        }
        if (!changed) {
            break;
        }
    }
    for (std::size_t vertex = 0; vertex < count; ++vertex) {
        if (!std::isfinite(result.distances[vertex])) {
            continue;
        }
        for (const auto& [neighbor, weight] : graph.adjacency()[vertex]) {
            if (result.distances[vertex] + weight < result.distances[neighbor] - 1e-12) {
                result.negative_cycle = true;
                break;
            }
        }
        if (result.negative_cycle) {
            break;
        }
    }
    return result;
}

AllPairsShortestPaths floyd_warshall(const Graph& graph) {
    const double infinity = std::numeric_limits<double>::infinity();
    const auto count = graph.vertex_count();
    AllPairsShortestPaths result;
    result.distances.assign(count, std::vector<double>(count, infinity));
    for (std::size_t i = 0; i < count; ++i) {
        result.distances[i][i] = 0.0;
        for (const auto& [neighbor, weight] : graph.adjacency()[i]) {
            if (weight < result.distances[i][neighbor]) {
                result.distances[i][neighbor] = weight;
            }
        }
    }
    for (std::size_t intermediate = 0; intermediate < count; ++intermediate) {
        for (std::size_t start = 0; start < count; ++start) {
            if (!std::isfinite(result.distances[start][intermediate])) {
                continue;
            }
            for (std::size_t end = 0; end < count; ++end) {
                if (!std::isfinite(result.distances[intermediate][end])) {
                    continue;
                }
                const double candidate = result.distances[start][intermediate] +
                                         result.distances[intermediate][end];
                if (candidate < result.distances[start][end]) {
                    result.distances[start][end] = candidate;
                }
            }
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (result.distances[i][i] < -1e-12) {
            result.negative_cycle = true;
            break;
        }
    }
    return result;
}

std::optional<std::vector<std::size_t>> topological_sort(const Graph& graph) {
    if (!graph.directed()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "topological sort requires a directed graph", "topological_sort");
    }
    const auto count = graph.vertex_count();
    std::vector<std::size_t> indegree(count, 0);
    for (const Edge& edge : graph.edges()) {
        ++indegree[edge.target];
    }
    std::queue<std::size_t> queue;
    for (std::size_t vertex = 0; vertex < count; ++vertex) {
        if (indegree[vertex] == 0) {
            queue.push(vertex);
        }
    }
    std::vector<std::size_t> order;
    order.reserve(count);
    while (!queue.empty()) {
        const std::size_t vertex = queue.front();
        queue.pop();
        order.push_back(vertex);
        for (const auto& [neighbor, weight] : graph.adjacency()[vertex]) {
            static_cast<void>(weight);
            if (--indegree[neighbor] == 0) {
                queue.push(neighbor);
            }
        }
    }
    if (order.size() != count) {
        return std::nullopt;
    }
    return order;
}

bool has_cycle(const Graph& graph) {
    if (graph.directed()) {
        return !topological_sort(graph).has_value();
    }
    UnionFind sets(graph.vertex_count());
    for (const Edge& edge : graph.edges()) {
        if (!sets.unite(edge.source, edge.target)) {
            return true;
        }
    }
    return false;
}

std::vector<std::vector<std::size_t>> weakly_connected_components(const Graph& graph) {
    const auto count = graph.vertex_count();
    Adjacency undirected(count);
    for (const Edge& edge : graph.edges()) {
        undirected[edge.source].emplace_back(edge.target, edge.weight);
        undirected[edge.target].emplace_back(edge.source, edge.weight);
    }
    std::vector<bool> visited(count, false);
    std::vector<std::vector<std::size_t>> components;
    for (std::size_t start = 0; start < count; ++start) {
        if (visited[start]) {
            continue;
        }
        std::vector<std::size_t> component;
        std::vector<std::size_t> stack{start};
        visited[start] = true;
        while (!stack.empty()) {
            const std::size_t vertex = stack.back();
            stack.pop_back();
            component.push_back(vertex);
            for (const auto& [neighbor, weight] : undirected[vertex]) {
                static_cast<void>(weight);
                if (!visited[neighbor]) {
                    visited[neighbor] = true;
                    stack.push_back(neighbor);
                }
            }
        }
        std::sort(component.begin(), component.end());
        components.push_back(std::move(component));
    }
    return components;
}

MinimumSpanningTree minimum_spanning_tree(const Graph& graph) {
    if (graph.directed()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "minimum spanning tree requires an undirected graph",
                               "minimum_spanning_tree");
    }
    MinimumSpanningTree result;
    const auto count = graph.vertex_count();
    std::vector<Edge> sorted = graph.edges();
    std::sort(sorted.begin(), sorted.end(), [](const Edge& lhs, const Edge& rhs) {
        return lhs.weight < rhs.weight;
    });
    UnionFind sets(count);
    for (const Edge& edge : sorted) {
        if (sets.unite(edge.source, edge.target)) {
            result.edges.push_back(edge);
            result.total_weight += edge.weight;
            if (result.edges.size() + 1 == count) {
                break;
            }
        }
    }
    result.connected = result.edges.size() + 1 >= count;
    if (count == 0) {
        result.connected = true;
    }
    return result;
}

}  // namespace atlas::graph
