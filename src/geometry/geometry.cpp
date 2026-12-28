#include "atlas/geometry/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::geometry {

namespace {

void require_finite(const Point2& point, const char* context) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument, "point must be finite", context);
    }
}

void require_finite(const Point3& point, const char* context) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument, "point must be finite", context);
    }
}

void require_line(const Line2& line,const char* context) {
    require_finite(line.point, context);
    require_finite(line.direction, context);
    if (line.direction.x == 0.0 && line.direction.y == 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "line direction must be nonzero", context);
    }
}

void require_radius(double radius, const char* context) {
    if (!std::isfinite(radius) || !(radius > 0.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "radius must be finite and positive", context);
    }
}

void require_tolerance(double tolerance, const char* context) {
    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "tolerance must be finite and non-negative", context);
    }
}

double cross2(const Point2& first, const Point2& second) {
    return first.x * second.y - first.y * second.x;
}

Point2 subtract(const Point2& first, const Point2& second) {
    return {first.x - second.x, first.y - second.y};
}

Point2 add_scaled(const Point2& base, const Point2& direction, double scale) {
    return {base.x + scale * direction.x, base.y + scale * direction.y};
}

double dot2(const Point2& first, const Point2& second) {
    return first.x * second.x + first.y * second.y;
}

double norm2(const Point2& point) {
    return std::hypot(point.x, point.y);
}

Point3 subtract(const Point3& first, const Point3& second) {
    return {first.x - second.x, first.y - second.y, first.z - second.z};
}

Point3 cross3(const Point3& first, const Point3& second) {
    return {first.y * second.z - first.z * second.y,
            first.z * second.x - first.x * second.z,
            first.x * second.y - first.y * second.x};
}

double dot3(const Point3& first, const Point3& second) {
    return first.x * second.x + first.y * second.y + first.z * second.z;
}

double norm3(const Point3& point) {
    return std::sqrt(dot3(point, point));
}

bool point_on_segment(const Point2& point, const Point2& start, const Point2& end,
                      double tolerance) {
    const Point2 segment = subtract(end, start);
    const Point2 offset = subtract(point, start);
    const double length = norm2(segment);
    if (length == 0.0) {
        return norm2(offset) <= tolerance;
    }
    if (std::abs(cross2(segment, offset)) > tolerance * length) {
        return false;
    }
    const double projection = dot2(offset, segment);
    return projection >= -tolerance * length &&
           projection <= dot2(segment, segment) + tolerance * length;
}

}  // namespace

double distance(const Point2& first, const Point2& second) {
    require_finite(first, "distance");
    require_finite(second, "distance");
    return norm2(subtract(first, second));
}

double distance(const Point3& first, const Point3& second) {
    require_finite(first, "distance");
    require_finite(second, "distance");
    return norm3(subtract(first, second));
}

Point2 midpoint(const Point2& first, const Point2& second) {
    require_finite(first, "midpoint");
    require_finite(second, "midpoint");
    return {0.5 * (first.x + second.x), 0.5 * (first.y + second.y)};
}

Point3 midpoint(const Point3& first, const Point3& second) {
    require_finite(first, "midpoint");
    require_finite(second, "midpoint");
    return {0.5 * (first.x + second.x), 0.5 * (first.y + second.y),
            0.5 * (first.z + second.z)};
}

Point2 closest_point_on_line(const Point2& point, const Line2& line) {
    require_finite(point, "closest_point_on_line");
    require_line(line, "closest_point_on_line");
    const double scale = dot2(subtract(point, line.point), line.direction) /
                         dot2(line.direction, line.direction);
    return add_scaled(line.point, line.direction, scale);
}

double distance_point_to_line(const Point2& point, const Line2& line) {
    return distance(point, closest_point_on_line(point, line));
}

std::optional<Point2> line_intersection(const Line2& first, const Line2& second,
                                        double tolerance) {
    require_line(first, "line_intersection");
    require_line(second, "line_intersection");
    require_tolerance(tolerance, "line_intersection");
    const double denominator = cross2(first.direction, second.direction);
    if (std::abs(denominator) <= tolerance) {
        return std::nullopt;
    }
    const double parameter =
        cross2(subtract(second.point, first.point), second.direction) / denominator;
    return add_scaled(first.point, first.direction, parameter);
}

double signed_polygon_area(const std::vector<Point2>& vertices) {
    for (const Point2& point : vertices) {
        require_finite(point, "signed_polygon_area");
    }
    if (vertices.size() < 3) {
        return 0.0;
    }
    double total = 0.0;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const Point2& current = vertices[i];
        const Point2& next = vertices[(i + 1) % vertices.size()];
        total += current.x * next.y - next.x * current.y;
    }
    return 0.5 * total;
}

double polygon_area(const std::vector<Point2>& vertices) {
    return std::abs(signed_polygon_area(vertices));
}

double polygon_perimeter(const std::vector<Point2>& vertices) {
    for (const Point2& point : vertices) {
        require_finite(point, "polygon_perimeter");
    }
    if (vertices.size() < 2) {
        return 0.0;
    }
    double total = 0.0;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        total += distance(vertices[i], vertices[(i + 1) % vertices.size()]);
    }
    return total;
}

bool point_in_polygon(const Point2& point, const std::vector<Point2>& polygon,
                      double tolerance) {
    require_finite(point, "point_in_polygon");
    require_tolerance(tolerance, "point_in_polygon");
    if (polygon.size() < 3) {
        return false;
    }
    for (const Point2& vertex : polygon) {
        require_finite(vertex, "point_in_polygon");
    }
    bool inside = false;
    for (std::size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
        const Point2& first = polygon[j];
        const Point2& second = polygon[i];
        if (point_on_segment(point, first, second, tolerance)) {
            return true;
        }
        const bool crosses = (first.y > point.y) != (second.y > point.y);
        if (crosses) {
            const double x_intersection =
                first.x + (point.y - first.y) * (second.x - first.x) / (second.y - first.y);
            if (point.x < x_intersection) {
                inside = !inside;
            }
        }
    }
    return inside;
}

std::vector<Point2> convex_hull(std::vector<Point2> points) {
    for (const Point2& point : points) {
        require_finite(point, "convex_hull");
    }
    std::sort(points.begin(), points.end(), [](const Point2& lhs, const Point2& rhs) {
        return lhs.x < rhs.x || (lhs.x == rhs.x && lhs.y < rhs.y);
    });
    points.erase(std::unique(points.begin(), points.end(), [](const Point2& lhs, const Point2& rhs) {
                     return lhs.x == rhs.x && lhs.y == rhs.y;
                 }),
                 points.end());
    if (points.size() <= 2) {
        return points;
    }
    std::vector<Point2> hull;
    hull.reserve(points.size() * 2);
    for (const Point2& point : points) {
        while (hull.size() >= 2 &&
               cross2(subtract(hull.back(), hull[hull.size() - 2]),
                      subtract(point, hull.back())) <= 0.0) {
            hull.pop_back();
        }
        hull.push_back(point);
    }
    const std::size_t lower_size = hull.size();
    for (std::size_t index = points.size() - 1; index > 0; --index) {
        const Point2& point = points[index - 1];
        while (hull.size() > lower_size &&
               cross2(subtract(hull.back(), hull[hull.size() - 2]),
                      subtract(point, hull.back())) <= 0.0) {
            hull.pop_back();
        }
        hull.push_back(point);
    }
    hull.pop_back();
    return hull;
}

bool circle_contains(const Circle2& circle, const Point2& point, double tolerance) {
    require_finite(circle.center, "circle_contains");
    require_radius(circle.radius, "circle_contains");
    require_finite(point, "circle_contains");
    require_tolerance(tolerance, "circle_contains");
    return distance(circle.center, point) <= circle.radius + tolerance;
}

bool sphere_contains(const Sphere3& sphere, const Point3& point, double tolerance) {
    require_finite(sphere.center, "sphere_contains");
    require_radius(sphere.radius, "sphere_contains");
    require_finite(point, "sphere_contains");
    require_tolerance(tolerance, "sphere_contains");
    return distance(sphere.center, point) <= sphere.radius + tolerance;
}

Plane3 plane_from_points(const Point3& first, const Point3& second, const Point3& third) {
    require_finite(first, "plane_from_points");
    require_finite(second, "plane_from_points");
    require_finite(third, "plane_from_points");
    const Point3 normal = cross3(subtract(second, first), subtract(third, first));
    if (norm3(normal) <= 1e-15) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "points must not be collinear", "plane_from_points");
    }
    Plane3 plane{normal.x, normal.y, normal.z, 0.0};
    plane.d = -(plane.a * first.x + plane.b * first.y + plane.c * first.z);
    return plane;
}

double signed_distance_to_plane(const Point3& point, const Plane3& plane) {
    require_finite(point, "signed_distance_to_plane");
    if (!std::isfinite(plane.a) || !std::isfinite(plane.b) || !std::isfinite(plane.c) ||
        !std::isfinite(plane.d)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "plane coefficients must be finite", "signed_distance_to_plane");
    }
    const double length = std::sqrt(plane.a * plane.a + plane.b * plane.b + plane.c * plane.c);
    if (length == 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "plane normal must be nonzero", "signed_distance_to_plane");
    }
    return (plane.a * point.x + plane.b * point.y + plane.c * point.z + plane.d) / length;
}

double distance_point_to_plane(const Point3& point, const Plane3& plane) {
    return std::abs(signed_distance_to_plane(point, plane));
}

Point3 project_point_on_plane(const Point3& point, const Plane3& plane) {
    require_finite(point, "project_point_on_plane");
    const double signed_distance = signed_distance_to_plane(point, plane);
    const double length = std::sqrt(plane.a * plane.a + plane.b * plane.b + plane.c * plane.c);
    return {point.x - signed_distance * plane.a / length,
            point.y - signed_distance * plane.b / length,
            point.z - signed_distance * plane.c / length};
}

std::optional<Point3> line_plane_intersection(const Point3& origin, const Point3& direction,
                                              const Plane3& plane, double tolerance) {
    require_finite(origin, "line_plane_intersection");
    require_finite(direction, "line_plane_intersection");
    if (direction.x == 0.0 && direction.y == 0.0 && direction.z == 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "line direction must be nonzero", "line_plane_intersection");
    }
    const double normal_length =
        std::sqrt(plane.a * plane.a + plane.b * plane.b + plane.c * plane.c);
    if (!std::isfinite(normal_length) || !(normal_length > 0.0) || !std::isfinite(plane.d)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "plane coefficients must be finite with nonzero normal",
                               "line_plane_intersection");
    }
    require_tolerance(tolerance, "line_plane_intersection");
    const double denominator = plane.a * direction.x + plane.b * direction.y +
                               plane.c * direction.z;
    if (std::abs(denominator) <= tolerance * normal_length * norm3(direction)) {
        return std::nullopt;
    }
    const double numerator =
        -(plane.a * origin.x + plane.b * origin.y + plane.c * origin.z + plane.d);
    const double parameter = numerator / denominator;
    return Point3{origin.x + parameter * direction.x, origin.y + parameter * direction.y,
                  origin.z + parameter * direction.z};
}

double triangle_area(const Point3& first, const Point3& second, const Point3& third) {
    require_finite(first, "triangle_area");
    require_finite(second, "triangle_area");
    require_finite(third, "triangle_area");
    return 0.5 * norm3(cross3(subtract(second, first), subtract(third, first)));
}

double tetrahedron_volume(const Point3& first, const Point3& second, const Point3& third,
                          const Point3& fourth) {
    require_finite(first, "tetrahedron_volume");
    require_finite(second, "tetrahedron_volume");
    require_finite(third, "tetrahedron_volume");
    require_finite(fourth, "tetrahedron_volume");
    const double volume =
        dot3(subtract(second, first), cross3(subtract(third, first), subtract(fourth, first)));
    return std::abs(volume) / 6.0;
}

}  // namespace atlas::geometry 
