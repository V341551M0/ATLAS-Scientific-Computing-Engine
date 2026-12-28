#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/graph/graph.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::graph::Graph;

Graph build_weighted_digraph() {
    Graph graph(5, true);
    graph.add_edge(0, 1, 4.0);
    graph.add_edge(0, 2, 1.0);
    graph.add_edge(2, 1, 2.0);
    graph.add_edge(1, 3, 1.0);
    graph.add_edge(2, 3, 5.0);
    graph.add_edge(3, 4, 3.0);
    return graph;
}

TEST(Graph, BreadthAndDepthFirstSearch) {
    Graph graph(5, true);
    graph.add_edge(0, 1);
    graph.add_edge(0, 2);
    graph.add_edge(1, 3);
    graph.add_edge(2, 3);
    graph.add_edge(3, 4);
    const auto bfs = atlas::graph::breadth_first_search(graph, 0);
    ASSERT_EQ(bfs.order.size(), 5U);
    EXPECT_EQ(bfs.order[0], 0U);
    EXPECT_EQ(bfs.order[1], 1U);
    EXPECT_EQ(bfs.order[2], 2U);
    EXPECT_EQ(bfs.order[3], 3U);
    EXPECT_EQ(bfs.order[4], 4U);
    EXPECT_EQ(bfs.depths[0], 0);
    EXPECT_EQ(bfs.depths[1], 1);
    EXPECT_EQ(bfs.depths[2], 1);
    EXPECT_EQ(bfs.depths[3], 2);
    EXPECT_EQ(bfs.depths[4], 3);
    EXPECT_EQ(bfs.parents[4], 3);

    const auto dfs = atlas::graph::depth_first_search(graph, 0);
    ASSERT_EQ(dfs.order.size(), 5U);
    EXPECT_EQ(dfs.order, (std::vector<std::size_t>{0, 1, 3, 4, 2}));
    EXPECT_EQ(dfs.parents[3], 1);
    EXPECT_THROW(atlas::graph::breadth_first_search(graph, 5), AtlasError);
    EXPECT_THROW(atlas::graph::depth_first_search(graph, 5), AtlasError);
}

TEST(Graph, DijkstraBellmanFordAndFloydWarshall) {
    const Graph graph = build_weighted_digraph();
    const auto dijkstra = atlas::graph::dijkstra(graph, 0);
    ASSERT_EQ(dijkstra.distances.size(), 5U);
    EXPECT_DOUBLE_EQ(dijkstra.distances[0], 0.0);
    EXPECT_DOUBLE_EQ(dijkstra.distances[1], 3.0);
    EXPECT_DOUBLE_EQ(dijkstra.distances[2], 1.0);
    EXPECT_DOUBLE_EQ(dijkstra.distances[3], 4.0);
    EXPECT_DOUBLE_EQ(dijkstra.distances[4], 7.0);
    EXPECT_EQ(dijkstra.path_to(4), (std::vector<std::size_t>{0, 2, 1, 3, 4}));
    EXPECT_TRUE(dijkstra.path_to(0) == std::vector<std::size_t>{0});
    EXPECT_EQ(dijkstra.path_to(1), (std::vector<std::size_t>{0, 2, 1}));
    EXPECT_THROW(dijkstra.path_to(9), AtlasError);

    const auto bellman = atlas::graph::bellman_ford(graph, 0);
    EXPECT_FALSE(bellman.negative_cycle);
    for (std::size_t i = 0; i < 5; ++i) {
        EXPECT_DOUBLE_EQ(bellman.distances[i], dijkstra.distances[i]);
    }
    EXPECT_EQ(bellman.path_to(4), (std::vector<std::size_t>{0, 2, 1, 3, 4}));

    const auto floyd = atlas::graph::floyd_warshall(graph);
    EXPECT_FALSE(floyd.negative_cycle);
    EXPECT_DOUBLE_EQ(floyd.distances[0][4], 7.0);
    EXPECT_DOUBLE_EQ(floyd.distances[2][4], 6.0);
    EXPECT_DOUBLE_EQ(floyd.distances[4][0], std::numeric_limits<double>::infinity());
    EXPECT_DOUBLE_EQ(floyd.distances[3][3], 0.0);

    Graph negative(4, true);
    negative.add_edge(0, 1, 4.0);
    negative.add_edge(0, 2, 5.0);
    negative.add_edge(1, 3, -2.0);
    negative.add_edge(2, 3, 3.0);
    const auto negative_paths = atlas::graph::bellman_ford(negative, 0);
    EXPECT_FALSE(negative_paths.negative_cycle);
    EXPECT_DOUBLE_EQ(negative_paths.distances[3], 2.0);
    EXPECT_THROW(atlas::graph::dijkstra(negative, 0), AtlasError);

    Graph negative_cycle(3, true);
    negative_cycle.add_edge(0, 1, 1.0);
    negative_cycle.add_edge(1, 2, -2.0);
    negative_cycle.add_edge(2, 1, -1.0);
    const auto cyclic_paths = atlas::graph::bellman_ford(negative_cycle, 0);
    EXPECT_TRUE(cyclic_paths.negative_cycle);
    EXPECT_THROW(cyclic_paths.path_to(2), AtlasError);
    const auto cyclic_floyd = atlas::graph::floyd_warshall(negative_cycle);
    EXPECT_TRUE(cyclic_floyd.negative_cycle);
}

TEST(Graph, TopologicalSortAndCycleDetection) {
    Graph dag(4, true);
    dag.add_edge(0, 1);
    dag.add_edge(0, 2);
    dag.add_edge(1, 3);
    dag.add_edge(2, 3);
    const auto order = atlas::graph::topological_sort(dag);
    ASSERT_TRUE(order.has_value());
    EXPECT_EQ(*order, (std::vector<std::size_t>{0, 1, 2, 3}));
    EXPECT_FALSE(atlas::graph::has_cycle(dag));

    Graph cycle(3, true);
    cycle.add_edge(0, 1);
    cycle.add_edge(1, 2);
    cycle.add_edge(2, 0);
    EXPECT_FALSE(atlas::graph::topological_sort(cycle).has_value());
    EXPECT_TRUE(atlas::graph::has_cycle(cycle));

    Graph undirected_cycle(3, false);
    undirected_cycle.add_edge(0, 1);
    undirected_cycle.add_edge(1, 2);
    undirected_cycle.add_edge(2, 0);
    EXPECT_TRUE(atlas::graph::has_cycle(undirected_cycle));
    // The undirected cycle stores three unique edges even though adjacency has six arcs.
    EXPECT_EQ(undirected_cycle.edge_count(), 3U);
    EXPECT_EQ(undirected_cycle.adjacency()[0].size(), 2U);
    EXPECT_THROW(atlas::graph::topological_sort(undirected_cycle), AtlasError);

    Graph tree(3, false);
    tree.add_edge(0, 1);
    tree.add_edge(1, 2);
    EXPECT_FALSE(atlas::graph::has_cycle(tree));
}

TEST(Graph, ConnectedComponentsAndMinimumSpanningTree) {
    Graph undirected(4, false);
    undirected.add_edge(0, 1, 1.0);
    undirected.add_edge(0, 2, 4.0);
    undirected.add_edge(1, 2, 2.0);
    undirected.add_edge(1, 3, 5.0);
    undirected.add_edge(2, 3, 1.0);
    const auto components = atlas::graph::weakly_connected_components(undirected);
    ASSERT_EQ(components.size(), 1U);
    EXPECT_EQ(components[0], (std::vector<std::size_t>{0, 1, 2, 3}));

    const auto tree = atlas::graph::minimum_spanning_tree(undirected);
    EXPECT_TRUE(tree.connected);
    EXPECT_EQ(tree.edges.size(), 3U);
    EXPECT_DOUBLE_EQ(tree.total_weight, 4.0);

    Graph disconnected(5, false);
    disconnected.add_edge(0, 1, 2.0);
    const auto disconnected_components = atlas::graph::weakly_connected_components(disconnected);
    ASSERT_EQ(disconnected_components.size(), 4U);
    EXPECT_EQ(disconnected_components[0], (std::vector<std::size_t>{0, 1}));
    EXPECT_EQ(disconnected_components[1], (std::vector<std::size_t>{2}));
    const auto partial = atlas::graph::minimum_spanning_tree(disconnected);
    EXPECT_FALSE(partial.connected);
    EXPECT_EQ(partial.edges.size(), 1U);
    EXPECT_DOUBLE_EQ(partial.total_weight, 2.0);

    Graph directed(3, true);
    directed.add_edge(0, 1);
    EXPECT_THROW(atlas::graph::minimum_spanning_tree(directed), AtlasError);

    Graph weak(5, true);
    weak.add_edge(0, 1);
    weak.add_edge(2, 1);
    weak.add_edge(3, 4);
    const auto weak_components = atlas::graph::weakly_connected_components(weak);
    ASSERT_EQ(weak_components.size(), 2U);
    EXPECT_EQ(weak_components[0], (std::vector<std::size_t>{0, 1, 2}));
    EXPECT_EQ(weak_components[1], (std::vector<std::size_t>{3, 4}));
}

TEST(Graph, ValidatesInputs) {
    Graph graph(3, true);
    EXPECT_THROW(graph.add_edge(0, 3), AtlasError);
    EXPECT_THROW(graph.add_edge(0, 1, std::numeric_limits<double>::quiet_NaN()), AtlasError);
    EXPECT_THROW(atlas::graph::dijkstra(graph, 4), AtlasError);
    EXPECT_THROW(atlas::graph::bellman_ford(graph, 4), AtlasError);
    Graph negative(2, true);
    negative.add_edge(0, 1, -1.0);
    EXPECT_THROW(atlas::graph::dijkstra(negative, 0), AtlasError);
    Graph empty;
    const auto result = atlas::graph::floyd_warshall(empty);
    EXPECT_TRUE(result.distances.empty());
    EXPECT_FALSE(result.negative_cycle);
    Graph empty_undirected(0, false);
    const auto mst = atlas::graph::minimum_spanning_tree(empty_undirected);
    EXPECT_TRUE(mst.connected);
    EXPECT_TRUE(mst.edges.empty());
    EXPECT_THROW(atlas::graph::minimum_spanning_tree(empty), AtlasError);
}

}  // namespace
