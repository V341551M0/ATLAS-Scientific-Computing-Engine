#pragma once

#include <functional>
#include <utility>
#include <vector>

#include "atlas/calculus/differentiation.hpp"
#include "atlas/calculus/integration.hpp"
#include "atlas/linear_algebra/vector.hpp"

namespace atlas::calculus {

using ParametricCurve = std::function<linear_algebra::Vector(double)>;
using ParametricSurface = std::function<linear_algebra::Vector(double, double)>;
using ScalarField = std::function<double(const linear_algebra::Vector&)>;
using VectorField = std::function<linear_algebra::Vector(const linear_algebra::Vector&)>;
using BivariateFunction = std::function<double(double, double)>;

struct TheoremVerification {
    double left_side{0.0};
    double right_side{0.0};
    double absolute_error{0.0};
};

double multiple_integral(const MultivariateFunction& function,
                         const std::vector<std::pair<double, double>>& bounds, int order = 12);
double double_integral(const MultivariateFunction& function, double ax, double bx, double ay,
                       double by, int order = 20);
double triple_integral(const MultivariateFunction& function, double ax, double bx, double ay,
                       double by, double az, double bz, int order = 12);

double divergence(const VectorField& field, const linear_algebra::Vector& point,
                  double h = 1e-5);
linear_algebra::Vector curl(const VectorField& field, const linear_algebra::Vector& point,
                            double h = 1e-5);

IntegrationResult line_integral_scalar(const ScalarField& field, const ParametricCurve& curve,
                                       double t0, double t1, int panels = 64);
IntegrationResult line_integral_vector(const VectorField& field, const ParametricCurve& curve,
                                       double t0, double t1, int panels = 64);
IntegrationResult surface_integral_scalar(const ScalarField& field,
                                          const ParametricSurface& surface, double u0, double u1,
                                          double v0, double v1, int order = 12);
IntegrationResult surface_integral_vector(const VectorField& field,
                                          const ParametricSurface& surface, double u0, double u1,
                                          double v0, double v1, int order = 12);

TheoremVerification verify_green_theorem(const BivariateFunction& p, const BivariateFunction& q,
                                         double x0, double x1,
                                         const std::function<double(double)>& y_lower,
                                         const std::function<double(double)>& y_upper,
                                         int order = 20, int boundary_panels = 64);
TheoremVerification verify_stokes_theorem(const VectorField& field,
                                          const ParametricSurface& surface, double u0, double u1,
                                          double v0, double v1, int order = 10,
                                          int boundary_panels = 64);
TheoremVerification verify_divergence_theorem(const VectorField& field, double x0, double x1,
                                              double y0, double y1, double z0, double z1,
                                              int order = 8);

}  // namespace atlas::calculus
