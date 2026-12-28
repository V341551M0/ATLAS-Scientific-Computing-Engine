#include "atlas/differential_equations/pde.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::differential_equations {

namespace {

using linear_algebra::Matrix;

void require_spatial_function(const SpatialFunction& function, const char* context) {
    if (!function) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "initial condition must not be empty", context);
    }
}

void require_bivariate_function(const BivariateField& function, const char* name,
                                const char* context) {
    if (!function) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must not be empty", context);
    }
}

void require_positive_finite(double value, const char* name, const char* context) {
    if (!std::isfinite(value) || !(value > 0.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be finite and positive", context);
    }
}

void require_grid(int spatial_points, int time_steps, const char* context) {
    if (spatial_points < 3) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "at least three spatial points are required", context);
    }
    if (time_steps <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "time steps must be positive", context);
    }
}

double checked_value(double value, const char* context) {
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "finite-difference evaluation produced a non-finite value",
                               context);
    }
    return value;
}

}  // namespace

PdeGridResult heat_equation_1d(double diffusivity, double length, const SpatialFunction& initial,
                               double left_boundary, double right_boundary, double final_time,
                               int spatial_points, int time_steps) {
    const char* context = "heat_equation_1d";
    require_positive_finite(diffusivity, "diffusivity", context);
    require_positive_finite(length, "length", context);
    require_spatial_function(initial, context);
    require_positive_finite(final_time, "final_time", context);
    require_grid(spatial_points, time_steps, context);
    if (!std::isfinite(left_boundary) || !std::isfinite(right_boundary)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "boundary values must be finite", context);
    }
    const double dx = length / static_cast<double>(spatial_points - 1);
    const double dt = final_time / static_cast<double>(time_steps);
    const double ratio = diffusivity * dt / (dx * dx);
    if (ratio > 0.5 + 1e-12) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "explicit heat scheme is unstable: require diffusivity*dt/dx^2 <= 0.5",
                               context);
    }

    Matrix values(time_steps + 1, spatial_points, 0.0);
    for (int i = 0; i < spatial_points; ++i) {
        const double x = static_cast<double>(i) * dx;
        values(0, static_cast<std::size_t>(i)) =
            checked_value(initial(x), context);
    }
    values(0, 0) = left_boundary;
    values(0, static_cast<std::size_t>(spatial_points - 1)) = right_boundary;
    for (int step = 1; step <= time_steps; ++step) {
        const auto current = static_cast<std::size_t>(step - 1);
        const auto next = static_cast<std::size_t>(step);
        values(next, 0) = left_boundary;
        values(next, static_cast<std::size_t>(spatial_points - 1)) = right_boundary;
        for (int i = 1; i + 1 < spatial_points; ++i) {
            const auto index = static_cast<std::size_t>(i);
            const double update =
                values(current, index) +
                ratio * (values(current, index - 1) - 2.0 * values(current, index) +
                         values(current, index + 1));
            values(next, index) = checked_value(update, context);
        }
    }
    return {values, dx, dt, final_time, time_steps, true};
}

PdeGridResult wave_equation_1d(double wave_speed, double length,
                               const SpatialFunction& initial_displacement,
                               const SpatialFunction& initial_velocity, double left_boundary,
                               double right_boundary, double final_time, int spatial_points,
                               int time_steps) {
    const char* context = "wave_equation_1d";
    require_positive_finite(wave_speed, "wave_speed", context);
    require_positive_finite(length, "length", context);
    require_spatial_function(initial_displacement, context);
    require_spatial_function(initial_velocity, context);
    require_positive_finite(final_time, "final_time", context);
    require_grid(spatial_points, time_steps, context);
    if (!std::isfinite(left_boundary) || !std::isfinite(right_boundary)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "boundary values must be finite", context);
    }
    const double dx = length / static_cast<double>(spatial_points - 1);
    const double dt = final_time / static_cast<double>(time_steps);
    const double courant = wave_speed * dt / dx;
    if (courant > 1.0 + 1e-12) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "explicit wave scheme violates CFL condition: require c*dt/dx <= 1",
                               context);
    }

    Matrix values(time_steps + 1, spatial_points, 0.0);
    for (int i = 0; i < spatial_points; ++i) {
        const double x = static_cast<double>(i) * dx;
        values(0, static_cast<std::size_t>(i)) =
            checked_value(initial_displacement(x), context);
    }
    values(0, 0) = left_boundary;
    values(0, static_cast<std::size_t>(spatial_points - 1)) = right_boundary;
    if (time_steps >= 1) {
        values(1, 0) = left_boundary;
        values(1, static_cast<std::size_t>(spatial_points - 1)) = right_boundary;
        for (int i = 1; i + 1 < spatial_points; ++i) {
            const auto index = static_cast<std::size_t>(i);
            const double x = static_cast<double>(i) * dx;
            const double second_difference = courant * courant *
                                             (values(0, index - 1) - 2.0 * values(0, index) +
                                              values(0, index + 1));
            const double value = values(0, index) + dt * initial_velocity(x) +
                                 0.5 * second_difference;
            values(1, index) = checked_value(value, context);
        }
    }
    for (int step = 2; step <= time_steps; ++step) {
        const auto previous = static_cast<std::size_t>(step - 2);
        const auto current = static_cast<std::size_t>(step - 1);
        const auto next = static_cast<std::size_t>(step);
        values(next, 0) = left_boundary;
        values(next, static_cast<std::size_t>(spatial_points - 1)) = right_boundary;
        for (int i = 1; i + 1 < spatial_points; ++i) {
            const auto index = static_cast<std::size_t>(i);
            const double value =
                2.0 * values(current, index) - values(previous, index) +
                courant * courant * (values(current, index - 1) -
                                     2.0 * values(current, index) +
                                     values(current, index + 1));
            values(next, index) = checked_value(value, context);
        }
    }
    return {values, dx, dt, final_time, time_steps, true};
}

PoissonResult solve_poisson_2d(double x_min, double x_max, double y_min, double y_max, int nx,
                               int ny, const BivariateField& source,
                               const BivariateField& boundary, double tolerance,
                               int max_iterations, double relaxation) {
    const char* context = "solve_poisson_2d";
    if (!std::isfinite(x_min) || !std::isfinite(x_max) || !std::isfinite(y_min) ||
        !std::isfinite(y_max) || !(x_min < x_max) || !(y_min < y_max)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "rectangle bounds must satisfy finite x_min<x_max and y_min<y_max",
                               context);
    }
    if (nx < 3 || ny < 3) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "at least three grid points per direction are required", context);
    }
    require_bivariate_function(source, "source", context);
    require_bivariate_function(boundary, "boundary", context);
    if (!(tolerance > 0.0) || !std::isfinite(tolerance)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "tolerance must be finite and positive", context);
    }
    if (max_iterations <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "max iterations must be positive", context);
    }
    if (!(relaxation > 0.0 && relaxation < 2.0) || !std::isfinite(relaxation)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "relaxation must lie strictly in (0, 2)", context);
    }

    const double hx = (x_max - x_min) / static_cast<double>(nx - 1);
    const double hy = (y_max - y_min) / static_cast<double>(ny - 1);
    const double inv_hx2 = 1.0 / (hx * hx);
    const double inv_hy2 = 1.0 / (hy * hy);
    const double denominator = 2.0 * (inv_hx2 + inv_hy2);
    Matrix values(static_cast<std::size_t>(nx), static_cast<std::size_t>(ny), 0.0);
    for (int i = 0; i < nx; ++i) {
        const double x = x_min + static_cast<double>(i) * hx;
        for (int j = 0; j < ny; ++j) {
            if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
                const double y = y_min + static_cast<double>(j) * hy;
                values(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) =
                    checked_value(boundary(x, y), context);
            }
        }
    }

    double residual = std::numeric_limits<double>::infinity();
    int iteration = 0;
    for (; iteration < max_iterations; ++iteration) {
        residual = 0.0;
        for (int i = 1; i + 1 < nx; ++i) {
            const double x = x_min + static_cast<double>(i) * hx;
            for (int j = 1; j + 1 < ny; ++j) {
                const double y = y_min + static_cast<double>(j) * hy;
                const auto row = static_cast<std::size_t>(i);
                const auto col = static_cast<std::size_t>(j);
                const double forcing = checked_value(source(x, y), context);
                const double target =
                    ((values(row - 1, col) + values(row + 1, col)) * inv_hx2 +
                     (values(row, col - 1) + values(row, col + 1)) * inv_hy2 - forcing) /
                    denominator;
                const double updated =
                    values(row, col) + relaxation * (target - values(row, col));
                residual = std::max(residual, std::abs(updated - values(row, col)));
                values(row, col) = updated;
            }
        }
        if (residual <= tolerance) {
            ++iteration;
            return {values, iteration, residual, true};
        }
    }
    return {values, iteration, residual, false};
}

}  // namespace atlas::differential_equations
