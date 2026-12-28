#pragma once

#include <functional>

#include "atlas/linear_algebra/matrix.hpp"

namespace atlas::differential_equations {

struct PdeGridResult {
    linear_algebra::Matrix values;
    double spatial_step{0.0};
    double time_step{0.0};
    double time{0.0};
    int time_steps{0};
    bool stable{false};
};

using SpatialFunction = std::function<double(double)>;
using BivariateField = std::function<double(double, double)>;

struct PoissonResult {
    linear_algebra::Matrix values;
    int iterations{0};
    double residual{0.0};
    bool converged{false};
};

PdeGridResult heat_equation_1d(double diffusivity, double length, const SpatialFunction& initial,
                               double left_boundary, double right_boundary, double final_time,
                               int spatial_points, int time_steps);

PdeGridResult wave_equation_1d(double wave_speed, double length,
                               const SpatialFunction& initial_displacement,
                               const SpatialFunction& initial_velocity, double left_boundary,
                               double right_boundary, double final_time, int spatial_points,
                               int time_steps);

PoissonResult solve_poisson_2d(double x_min, double x_max, double y_min, double y_max, int nx,
                               int ny, const BivariateField& source,
                               const BivariateField& boundary, double tolerance = 1e-10,
                               int max_iterations = 10000, double relaxation = 1.0);

}  // namespace atlas::differential_equations
