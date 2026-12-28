#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "atlas/linear_algebra/vector.hpp"

namespace atlas::statistics {

struct DescriptiveSummary {
    std::size_t count{0};
    double mean{0.0};
    double median{0.0};
    double minimum{0.0};
    double maximum{0.0};
    double range{0.0};
    double sample_variance{0.0};
    double sample_standard_deviation{0.0};
    double q1{0.0};
    double q3{0.0};
    double iqr{0.0};
    double skewness{0.0};
    double excess_kurtosis{0.0};
};

double mean(const linear_algebra::Vector& data);
double weighted_mean(const linear_algebra::Vector& data, const linear_algebra::Vector& weights);
double median(const linear_algebra::Vector& data);
std::vector<double> modes(const linear_algebra::Vector& data);
double minimum(const linear_algebra::Vector& data);
double maximum(const linear_algebra::Vector& data);
double range(const linear_algebra::Vector& data);
double quantile(const linear_algebra::Vector& data, double probability);
std::pair<double, double> quartiles(const linear_algebra::Vector& data);
double interquartile_range(const linear_algebra::Vector& data);
double population_variance(const linear_algebra::Vector& data);
double sample_variance(const linear_algebra::Vector& data);
double population_standard_deviation(const linear_algebra::Vector& data);
double sample_standard_deviation(const linear_algebra::Vector& data);
double mean_absolute_deviation(const linear_algebra::Vector& data);
double root_mean_square(const linear_algebra::Vector& data);
double skewness(const linear_algebra::Vector& data);
double excess_kurtosis(const linear_algebra::Vector& data);
linear_algebra::Vector z_scores(const linear_algebra::Vector& data, bool sample = true);

double population_covariance(const linear_algebra::Vector& x, const linear_algebra::Vector& y);
double sample_covariance(const linear_algebra::Vector& x, const linear_algebra::Vector& y);
double pearson_correlation(const linear_algebra::Vector& x, const linear_algebra::Vector& y);
double spearman_correlation(const linear_algebra::Vector& x, const linear_algebra::Vector& y);

DescriptiveSummary summarize(const linear_algebra::Vector& data);

}  // namespace atlas::statistics
