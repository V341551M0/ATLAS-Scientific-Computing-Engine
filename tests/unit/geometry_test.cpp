#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/geometry/geometry.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::geometry::Line2;
using atlas::geometry::Plane3;
using atlas::geometry::Point2;
using atlas::geometry::Point3;

TEST(Geometry, ComputesPlanarDistancesAndLineIntersections) {
    EXPECT_DOUBLE_EQ(atlas::geometry::distance(Point2{0.0, 0.0}, Point2{3.0, 4.0}), 5.0);
    const Point2 middle = atlas::geometry::midpoint(Point2{0.0, 0.0}, Point2{4.0, 2.0});
    EXPECT_DOUBLE_EQ(middle.x, 2.0);
    EXPECT_DOUBLE_EQ(middle.y, 1.0);

    const Line2 diagonal{Point2{0.0, 0.0}, Point2{1.0, 1.0}};
    EXPECT_NEAR(atlas::geometry::distance_point_to_line(Point2{1.0, -1.0}, diagonal),
                std::sqrt(2.0), 1e-12);
    const Point2 closest =
        atlas::geometry::closest_point_on_line(Point2{2.0, 0.0}, diagonal);
    EXPECT_NEAR(closest.x, 1.0, 1e-12);
    EXPECT_NEAR(closest.y, 1.0, 1e-12);

    const Line2 horizontal{Point2{0.0, 0.0}, Point2{1.0, 0.0}};
    const Line2 vertical{Point2{2.0, 0.0}, Point2{0.0, 1.0}};
    const auto intersection = atlas::geometry::line_intersection(horizontal, vertical);
    ASSERT_TRUE(intersection.has_value());
    EXPECT_NEAR(intersection->x, 2.0, 1e-12);
    EXPECT_NEAR(intersection->y, 0.0, 1e-12);
    EXPECT_FALSE(atlas::geometry::line_intersection(
                     horizontal, Line2{Point2{0.0, 1.0}, Point2{1.0, 0.0}})
                     .has_value());
    EXPECT_FALSE(atlas::geometry::line_intersection(
                     horizontal, Line2{Point2{1.0, 0.0}, Point2{2.0, 0.0}})
                     .has_value());
}

TEST(Geometry, ComputesPolygonAreaPerimeterAndContainment) {
    const std::vector<Point2> square{{0.0, 0.0}, {2.0, 0.0}, {2.0, 2.0}, {0.0, 2.0}};
    EXPECT_DOUBLE_EQ(atlas::geometry::signed_polygon_area(square), 4.0);
    EXPECT_DOUBLE_EQ(atlas::geometry::polygon_area(square), 4.0);
    EXPECT_DOUBLE_EQ(atlas::geometry::polygon_perimeter(square), 8.0);
    std::vector<Point2> clockwise(square.rbegin(), square.rend());
    EXPECT_DOUBLE_EQ(atlas::geometry::signed_polygon_area(clockwise), -4.0);
    EXPECT_DOUBLE_EQ(atlas::geometry::polygon_area(clockwise), 4.0);

    EXPECT_TRUE(atlas::geometry::point_in_polygon(Point2{1.0, 1.0}, square));
    EXPECT_TRUE(atlas::geometry::point_in_polygon(Point2{0.0, 1.0}, square));
    EXPECT_FALSE(atlas::geometry::point_in_polygon(Point2{3.0, 1.0}, square));
    EXPECT_FALSE(atlas::geometry::point_in_polygon(Point2{1.0, 1.0}, {{0.0, 0.0}}));
}

TEST(Geometry, ComputesConvexHull) {
    std::vector<Point2> points{{0.0, 0.0}, {1.0, 0.0}, {2.0, 0.0}, {2.0, 2.0},
                               {0.0, 2.0}, {1.0, 1.0}, {0.0, 0.0}};
    const auto hull = atlas::geometry::convex_hull(points);
    ASSERT_EQ(hull.size(), 4U);
    EXPECT_DOUBLE_EQ(hull[0].x, 0.0);
    EXPECT_DOUBLE_EQ(hull[0].y, 0.0);
    EXPECT_DOUBLE_EQ(hull[1].x, 2.0);
    EXPECT_DOUBLE_EQ(hull[1].y, 0.0);
    EXPECT_DOUBLE_EQ(hull[2].x, 2.0);
    EXPECT_DOUBLE_EQ(hull[2].y, 2.0);
    EXPECT_DOUBLE_EQ(hull[3].x, 0.0);
    EXPECT_DOUBLE_EQ(hull[3].y, 2.0);
    EXPECT_DOUBLE_EQ(atlas::geometry::polygon_area(hull), 4.0);

    const auto collinear =
        atlas::geometry::convex_hull({{0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}});
    ASSERT_EQ(collinear.size(), 2U);
    EXPECT_DOUBLE_EQ(collinear[0].x, 0.0);
    EXPECT_DOUBLE_EQ(collinear[1].x, 2.0);
}

TEST(Geometry, ComputesPlaneDistancesIntersectionsAndVolumes) {
    EXPECT_DOUBLE_EQ(atlas::geometry::distance(Point3{0.0, 0.0, 0.0}, Point3{0.0, 4.0, 3.0}),
                     5.0);
    const auto plane = atlas::geometry::plane_from_points(
        Point3{0.0, 0.0, 0.0}, Point3{1.0, 0.0, 0.0}, Point3{0.0, 1.0, 0.0});
    EXPECT_NEAR(plane.a, 0.0, 1e-15);
    EXPECT_NEAR(plane.b, 0.0, 1e-15);
    EXPECT_NEAR(plane.c, 1.0, 1e-15);
    EXPECT_NEAR(plane.d, 0.0, 1e-15);
    EXPECT_DOUBLE_EQ(atlas::geometry::signed_distance_to_plane(Point3{0.0, 0.0, 3.0}, plane),
                     3.0);
    EXPECT_DOUBLE_EQ(atlas::geometry::distance_point_to_plane(Point3{0.0, 0.0, -3.0}, plane),
                     3.0);
    const Point3 projected =
        atlas::geometry::project_point_on_plane(Point3{1.0, 2.0, 3.0}, plane);
    EXPECT_DOUBLE_EQ(projected.x, 1.0);
    EXPECT_DOUBLE_EQ(projected.y, 2.0);
    EXPECT_DOUBLE_EQ(projected.z, 0.0);

    const auto hit = atlas::geometry::line_plane_intersection(
        Point3{0.0, 0.0, 2.0}, Point3{0.0, 0.0, -1.0}, plane);
    ASSERT_TRUE(hit.has_value());
    EXPECT_NEAR(hit->z, 0.0, 1e-12);
    EXPECT_FALSE(atlas::geometry::line_plane_intersection(
                     Point3{0.0, 0.0, 1.0}, Point3{1.0, 0.0, 0.0}, plane)
                     .has_value());

    EXPECT_NEAR(atlas::geometry::triangle_area(Point3{0.0, 0.0, 0.0}, Point3{3.0, 0.0, 0.0},
                                               Point3{0.0, 4.0, 0.0}),
                6.0, 1e-12);
    EXPECT_NEAR(atlas::geometry::tetrahedron_volume(Point3{0.0, 0.0, 0.0}, Point3{1.0, 0.0, 0.0},
                                                    Point3{0.0, 1.0, 0.0},
                                                    Point3{0.0, 0.0, 1.0}),
                1.0 / 6.0, 1e-12);
}

TEST(Geometry, HandlesContainmentAndValidatesInputs) {
    const atlas::geometry::Circle2 circle{Point2{1.0, 1.0}, 2.0};
    EXPECT_TRUE(atlas::geometry::circle_contains(circle, Point2{3.0, 1.0}));
    EXPECT_FALSE(atlas::geometry::circle_contains(circle, Point2{3.1, 1.0}));
    const atlas::geometry::Sphere3 sphere{Point3{0.0, 0.0, 0.0}, 2.0};
    EXPECT_TRUE(atlas::geometry::sphere_contains(sphere, Point3{0.0, 0.0, 1.5}));
    EXPECT_FALSE(atlas::geometry::sphere_contains(sphere, Point3{3.0, 0.0, 0.0}));

    EXPECT_THROW(atlas::geometry::distance(Point2{std::numeric_limits<double>::quiet_NaN(), 0.0},
                                           Point2{0.0, 0.0}),
                 AtlasError);
    EXPECT_THROW(atlas::geometry::closest_point_on_line(Point2{0.0, 0.0},
                                                        Line2{Point2{0.0, 0.0},
                                                              Point2{0.0, 0.0}}),
                 AtlasError);
    EXPECT_THROW(atlas::geometry::line_intersection(
                     Line2{Point2{0.0, 0.0}, Point2{1.0, 0.0}},
                     Line2{Point2{0.0, 0.0}, Point2{0.0, 1.0}}, -1.0),
                 AtlasError);
    EXPECT_THROW(atlas::geometry::point_in_polygon(Point2{0.0, 0.0}, {{0.0, 0.0}}, -1.0),
                 AtlasError);
    EXPECT_THROW(atlas::geometry::plane_from_points(Point3{0.0, 0.0, 0.0}, Point3{1.0, 1.0, 1.0},
                                                    Point3{2.0, 2.0, 2.0}),
                 AtlasError);
    const Plane3 invalid_plane{0.0, 0.0, 0.0, 0.0};
    EXPECT_THROW(atlas::geometry::signed_distance_to_plane(Point3{0.0, 0.0, 0.0}, invalid_plane),
                 AtlasError);
    EXPECT_THROW(atlas::geometry::line_plane_intersection(
                     Point3{0.0, 0.0, 0.0}, Point3{0.0, 0.0, 0.0}, Plane3{0.0, 0.0, 1.0, 0.0}),
                 AtlasError);
    EXPECT_THROW(atlas::geometry::convex_hull({{std::numeric_limits<double>::infinity(), 0.0}}),
                 AtlasError);
    EXPECT_THROW(atlas::geometry::circle_contains(atlas::geometry::Circle2{Point2{0.0, 0.0}, 0.0},
                                                  Point2{0.0, 0.0}),
                 AtlasError);
}

}  // namespace
