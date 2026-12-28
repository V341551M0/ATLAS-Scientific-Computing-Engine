#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/statistics/descriptive.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::linear_algebra::Vector;

TEST(DescriptiveStatistics, ComputesCentralTendencyAndSpread) {
    const Vector data{2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};
    EXPECT_DOUBLE_EQ(atlas::statistics::mean(data), 5.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::median(data), 4.5);
    EXPECT_DOUBLE_EQ(atlas::statistics::minimum(data), 2.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::maximum(data), 9.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::range(data), 7.0);
    EXPECT_NEAR(atlas::statistics::population_variance(data), 4.0, 1e-12);
    EXPECT_NEAR(atlas::statistics::sample_variance(data), 32.0 / 7.0, 1e-12);
    EXPECT_DOUBLE_EQ(atlas::statistics::population_standard_deviation(data), 2.0);
    EXPECT_NEAR(atlas::statistics::sample_standard_deviation(data), std::sqrt(32.0 / 7.0),
                1e-12);
    EXPECT_DOUBLE_EQ(atlas::statistics::mean_absolute_deviation(data), 1.5);
    EXPECT_NEAR(atlas::statistics::root_mean_square(data), std::sqrt(29.0), 1e-12);
}

TEST(DescriptiveStatistics, ComputesQuantilesModesAndShape) {
    const Vector data{2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};
    const auto [q1, q3] = atlas::statistics::quartiles(data);
    EXPECT_NEAR(q1, 4.0, 1e-12);
    EXPECT_NEAR(q3, 5.5, 1e-12);
    EXPECT_NEAR(atlas::statistics::interquartile_range(data), 1.5, 1e-12);
    EXPECT_NEAR(atlas::statistics::quantile(Vector{1.0, 2.0, 3.0, 4.0}, 0.0), 1.0, 1e-12);
    EXPECT_NEAR(atlas::statistics::quantile(Vector{1.0, 2.0, 3.0, 4.0}, 0.25), 1.75, 1e-12);
    EXPECT_NEAR(atlas::statistics::quantile(Vector{1.0, 2.0, 3.0, 4.0}, 0.5), 2.5, 1e-12);
    EXPECT_NEAR(atlas::statistics::quantile(Vector{1.0, 2.0, 3.0, 4.0}, 0.75), 3.25, 1e-12);
    EXPECT_NEAR(atlas::statistics::quantile(Vector{7.0}, 0.63), 7.0, 1e-12);

    const auto mode_values = atlas::statistics::modes(data);
    ASSERT_EQ(mode_values.size(), 1U);
    EXPECT_DOUBLE_EQ(mode_values[0], 4.0);
    const auto bimodal = atlas::statistics::modes(Vector{1.0, 1.0, 2.0, 2.0, 3.0});
    ASSERT_EQ(bimodal.size(), 2U);
    EXPECT_DOUBLE_EQ(bimodal[0], 1.0);
    EXPECT_DOUBLE_EQ(bimodal[1], 2.0);

    EXPECT_NEAR(atlas::statistics::skewness(data), 0.65625, 1e-12);
    EXPECT_NEAR(atlas::statistics::excess_kurtosis(data), -0.21875, 1e-12);
}

TEST(DescriptiveStatistics, ComputesWeightedMeanAndZScores) {
    const Vector data{1.0, 2.0, 3.0};
    const Vector weights{1.0, 0.0, 1.0};
    EXPECT_DOUBLE_EQ(atlas::statistics::weighted_mean(data, weights), 2.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::weighted_mean(data, Vector{1.0, 2.0, 1.0}), 2.0);

    const Vector z = atlas::statistics::z_scores(data, true);
    ASSERT_EQ(z.size(), 3U);
    EXPECT_NEAR(z[0], -1.0, 1e-12);
    EXPECT_NEAR(z[1], 0.0, 1e-12);
    EXPECT_NEAR(z[2], 1.0, 1e-12);
    const Vector population_z = atlas::statistics::z_scores(data, false);
    EXPECT_NEAR(population_z[0], -1.0 / std::sqrt(2.0 / 3.0), 1e-12);
    EXPECT_NEAR(population_z[0] + population_z[1] + population_z[2], 0.0, 1e-12);
}

TEST(DescriptiveStatistics, ComputesCovarianceAndCorrelations) {
    const Vector x{1.0, 2.0, 3.0};
    const Vector y{2.0, 4.0, 6.0};
    EXPECT_NEAR(atlas::statistics::population_covariance(x, y), 4.0 / 3.0, 1e-12);
    EXPECT_NEAR(atlas::statistics::sample_covariance(x, y), 2.0, 1e-12);
    EXPECT_NEAR(atlas::statistics::pearson_correlation(x, y), 1.0, 1e-12);
    EXPECT_NEAR(atlas::statistics::pearson_correlation(x, Vector{6.0, 4.0, 2.0}), -1.0, 1e-12);

    const Vector ordinal_x{1.0, 2.0, 3.0};
    const Vector ordinal_y{10.0, 30.0, 20.0};
    EXPECT_NEAR(atlas::statistics::spearman_correlation(ordinal_x, ordinal_y), 0.5, 1e-12);
    const double tied = atlas::statistics::spearman_correlation(Vector{1.0, 2.0, 2.0, 3.0},
                                                                Vector{1.0, 2.0, 3.0, 4.0});
    EXPECT_GT(tied, 0.9);
    EXPECT_LE(tied, 1.0);
}

TEST(DescriptiveStatistics, SummarizesData) {
    const Vector data{2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};
    const auto summary = atlas::statistics::summarize(data);
    EXPECT_EQ(summary.count, 8U);
    EXPECT_DOUBLE_EQ(summary.mean, 5.0);
    EXPECT_DOUBLE_EQ(summary.median, 4.5);
    EXPECT_DOUBLE_EQ(summary.minimum, 2.0);
    EXPECT_DOUBLE_EQ(summary.maximum, 9.0);
    EXPECT_NEAR(summary.sample_variance, 32.0 / 7.0, 1e-12);
    EXPECT_NEAR(summary.q1, 4.0, 1e-12);
    EXPECT_NEAR(summary.q3, 5.5, 1e-12);
    EXPECT_NEAR(summary.skewness, 0.65625, 1e-12);
    EXPECT_NEAR(summary.excess_kurtosis, -0.21875, 1e-12);
    const auto single = atlas::statistics::summarize(Vector{5.0});
    EXPECT_EQ(single.count, 1U);
    EXPECT_DOUBLE_EQ(single.mean, 5.0);
    EXPECT_DOUBLE_EQ(single.sample_variance, 0.0);
    EXPECT_DOUBLE_EQ(single.sample_standard_deviation, 0.0);
}

TEST(DescriptiveStatistics, ValidatesAndRejectsDegenerateInputs) {
    const Vector valid{1.0, 2.0, 3.0};
    EXPECT_THROW(atlas::statistics::mean(Vector{}), AtlasError);
    EXPECT_THROW(atlas::statistics::median(Vector{}), AtlasError);
    EXPECT_THROW(atlas::statistics::modes(Vector{}), AtlasError);
    EXPECT_THROW(atlas::statistics::mean(Vector{1.0, std::numeric_limits<double>::quiet_NaN()}),
                 AtlasError);
    EXPECT_THROW(atlas::statistics::quantile(valid, -0.1), AtlasError);
    EXPECT_THROW(atlas::statistics::quantile(valid, 1.1), AtlasError);
    EXPECT_THROW(atlas::statistics::sample_variance(Vector{1.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::weighted_mean(valid, Vector{1.0, 2.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::weighted_mean(valid, Vector{1.0, -1.0, 1.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::weighted_mean(valid, Vector{0.0, 0.0, 0.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::skewness(Vector{1.0, 1.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::excess_kurtosis(Vector{1.0, 1.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::z_scores(Vector{1.0, 1.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::sample_covariance(valid, Vector{1.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::population_covariance(valid, Vector{1.0, 2.0, 3.0, 4.0}),
                 AtlasError);
    EXPECT_THROW(atlas::statistics::pearson_correlation(valid, Vector{2.0, 2.0, 2.0}), AtlasError);
    EXPECT_THROW(atlas::statistics::spearman_correlation(valid, Vector{2.0, 2.0, 2.0}), AtlasError);
}

}  // namespace
