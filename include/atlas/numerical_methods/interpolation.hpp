#pragma once

#include <cstddef>

#include "atlas/linear_algebra/vector.hpp"

namespace atlas::numerical_methods {

class BarycentricInterpolator {
public:
    BarycentricInterpolator(linear_algebra::Vector nodes, linear_algebra::Vector values);

    double evaluate(double x) const;

    std::size_t size() const noexcept { return nodes_.size(); }
    const linear_algebra::Vector& nodes() const noexcept { return nodes_; }
    const linear_algebra::Vector& values() const noexcept { return values_; }
    const linear_algebra::Vector& weights() const noexcept { return weights_; }

private:
    linear_algebra::Vector nodes_;
    linear_algebra::Vector values_;
    linear_algebra::Vector weights_;
};

double lagrange_interpolate(const linear_algebra::Vector& nodes,
                            const linear_algebra::Vector& values, double x);

linear_algebra::Vector newton_divided_differences(const linear_algebra::Vector& nodes,
                                                  const linear_algebra::Vector& values);
double evaluate_newton_polynomial(const linear_algebra::Vector& nodes,
                                  const linear_algebra::Vector& coefficients, double x);

linear_algebra::Vector chebyshev_nodes(int count, double a = -1.0, double b = 1.0);

struct CubicSpline {
    linear_algebra::Vector nodes;
    linear_algebra::Vector a;
    linear_algebra::Vector b;
    linear_algebra::Vector c;
    linear_algebra::Vector d;

    std::size_t segments() const noexcept { return nodes.size() > 0 ? nodes.size() - 1 : 0; }
    double evaluate(double x) const;
    double derivative(double x) const;
    double second_derivative(double x) const;
};

CubicSpline natural_cubic_spline(const linear_algebra::Vector& nodes,
                                 const linear_algebra::Vector& values);

}  // namespace atlas::numerical_methods
