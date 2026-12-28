#pragma once

#include <optional>
#include <vector>

namespace atlas::geometry {

struct Point2 {
    double x{0.0};
    double y{0.0};
};

struct Point3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

struct Line2 {
    Point2 point;
    Point2 direction;
};

struct Plane3 {
    double a{0.0};
    double b{0.0};
    double c{0.0};
    double d{0.0};
};

struct Circle2 {
    Point2 center;
    double radius{0.0};
};

struct Sphere3 {
    Point3 center;
    double radius{0.0};
};

double distance(const Point2& first, const Point2& second);
double distance(const Point3& first, const Point3& second);
Point2 midpoint(const Point2& first, const Point2& second);
Point3 midpoint(const Point3& first, const Point3& second);

double distance_point_to_line(const Point2& point, const Line2& line);
Point2 closest_point_on_line(const Point2& point, const Line2& line);
std::optional<Point2> line_intersection(const Line2& first, const Line2& second,
                                        double tolerance = 1e-12);

double signed_polygon_area(const std::vector<Point2>& vertices);
double polygon_area(const std::vector<Point2>& vertices);
double polygon_perimeter(const std::vector<Point2>& vertices);
bool point_in_polygon(const Point2& point, const std::vector<Point2>& polygon,
                      double tolerance = 1e-12);
std::vector<Point2> convex_hull(std::vector<Point2> points);

bool circle_contains(const Circle2& circle, const Point2& point, double tolerance = 1e-12);
bool sphere_contains(const Sphere3& sphere, const Point3& point, double tolerance = 1e-12);

Plane3 plane_from_points(const Point3& first, const Point3& second, const Point3& third);
double signed_distance_to_plane(const Point3& point, const Plane3& plane);
double distance_point_to_plane(const Point3& point, const Plane3& plane);
Point3 project_point_on_plane(const Point3& point, const Plane3& plane);
std::optional<Point3> line_plane_intersection(const Point3& origin, const Point3& direction,
                                              const Plane3& plane,
                                              double tolerance = 1e-12);

double triangle_area(const Point3& first, const Point3& second, const Point3& third);
double tetrahedron_volume(const Point3& first, const Point3& second, const Point3& third,
                          const Point3& fourth);

}  // namespace atlas::geometry
