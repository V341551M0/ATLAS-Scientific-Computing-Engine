#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/statistics/distributions.hpp"

namespace {

using atlas::core::AtlasError;

TEST(Distributions, NormalDistribution) {
    const double pi = std::acos(-1.0);
    EXPECT_NEAR(atlas::statistics::normal_pdf(0.0), 1.0 / std::sqrt(2.0 * pi), 1e-12);
    EXPECT_NEAR(atlas::statistics::normal_cdf(0.0), 0.5, 1e-15);
    EXPECT_NEAR(atlas::statistics::normal_cdf(1.96), 0.9750021048517795, 1e-12);
    EXPECT_NEAR(atlas::statistics::normal_cdf(-1.96), 0.0249978951482205, 1e-12);
    EXPECT_NEAR(atlas::statistics::normal_pdf(2.0, 2.0, 3.0), 1.0 / (3.0 * std::sqrt(2.0 * pi)),
                1e-12);
    EXPECT_NEAR(atlas::statistics::normal_cdf(2.0, 2.0, 3.0), 0.5, 1e-15);

    EXPECT_NEAR(atlas::statistics::normal_quantile(0.5), 0.0, 1e-14);
    EXPECT_NEAR(atlas::statistics::normal_quantile(0.975), 1.959963984540054, 1e-12);
    EXPECT_NEAR(atlas::statistics::normal_quantile(0.025), -1.959963984540054, 1e-12);
    for (double probability : {0.001, 0.1, 0.25, 0.75, 0.9, 0.999}) {
        const double value = atlas::statistics::normal_quantile(probability, 2.0, 3.0);
        EXPECT_NEAR(atlas::statistics::normal_cdf(value, 2.0, 3.0), probability, 1e-12);
    }
}

TEST(Distributions, UniformExponentialAndQuantiles) {
    EXPECT_DOUBLE_EQ(atlas::statistics::uniform_pdf(3.0, 2.0, 6.0), 0.25);
    EXPECT_DOUBLE_EQ(atlas::statistics::uniform_pdf(1.0, 2.0, 6.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::uniform_pdf(7.0, 2.0, 6.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::uniform_cdf(1.0, 2.0, 6.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::uniform_cdf(4.0, 2.0, 6.0), 0.5);
    EXPECT_DOUBLE_EQ(atlas::statistics::uniform_cdf(7.0, 2.0, 6.0), 1.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::uniform_quantile(0.25, 2.0, 6.0), 3.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::uniform_quantile(1.0, 2.0, 6.0), 6.0);

    EXPECT_DOUBLE_EQ(atlas::statistics::exponential_pdf(0.0, 2.0), 2.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::exponential_pdf(-1.0, 2.0), 0.0);
    EXPECT_NEAR(atlas::statistics::exponential_pdf(1.0, 2.0), 2.0 * std::exp(-2.0), 1e-15);
    EXPECT_DOUBLE_EQ(atlas::statistics::exponential_cdf(-1.0, 2.0), 0.0);
    EXPECT_NEAR(atlas::statistics::exponential_cdf(1.0, 2.0), -std::expm1(-2.0), 1e-15);
    EXPECT_NEAR(atlas::statistics::exponential_quantile(0.5, 2.0), std::log(2.0) / 2.0, 1e-12);
    for (double probability : {0.0, 0.1, 0.5, 0.9, 0.99}) {
        EXPECT_NEAR(atlas::statistics::exponential_cdf(
                        atlas::statistics::exponential_quantile(probability, 2.0), 2.0),
                    probability, 1e-12);
    }
}

TEST(Distributions, BinomialAndPoissonMassFunctions) {
    EXPECT_NEAR(atlas::statistics::binomial_pmf(3, 10, 0.3), 0.266827932, 1e-9);
    EXPECT_NEAR(atlas::statistics::binomial_cdf(3, 10, 0.3), 0.6496107184, 1e-9);
    EXPECT_DOUBLE_EQ(atlas::statistics::binomial_pmf(-1, 5, 0.5), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::binomial_pmf(6, 5, 0.5), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::binomial_pmf(0, 5, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::binomial_pmf(1, 5, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::binomial_pmf(5, 5, 1.0), 1.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::binomial_cdf(4, 5, 1.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::binomial_cdf(-1, 5, 0.5), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::binomial_cdf(5, 5, 0.5), 1.0);

    EXPECT_NEAR(atlas::statistics::poisson_pmf(0, 2.0), std::exp(-2.0), 1e-12);
    EXPECT_NEAR(atlas::statistics::poisson_pmf(3, 2.0), 4.0 * std::exp(-2.0) / 3.0, 1e-12);
    EXPECT_NEAR(atlas::statistics::poisson_cdf(2, 2.0), 5.0 * std::exp(-2.0), 1e-12);
    EXPECT_DOUBLE_EQ(atlas::statistics::poisson_pmf(-1, 2.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::poisson_pmf(0, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::poisson_cdf(0, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::poisson_cdf(-1, 2.0), 0.0);
}

TEST(Distributions, BetaAndGammaDistributions) {
    EXPECT_NEAR(atlas::statistics::beta_pdf(0.5, 2.0, 3.0), 1.5, 1e-12);
    EXPECT_NEAR(atlas::statistics::beta_cdf(0.5, 2.0, 3.0), 0.6875, 1e-11);
    EXPECT_DOUBLE_EQ(atlas::statistics::beta_pdf(-0.1, 2.0, 2.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::beta_pdf(1.1, 2.0, 2.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::beta_cdf(0.0, 2.0, 2.0), 0.0);
    EXPECT_DOUBLE_EQ(atlas::statistics::beta_cdf(1.0, 2.0, 2.0), 1.0);

    EXPECT_NEAR(atlas::statistics::gamma_pdf(1.0, 2.0, 1.0), std::exp(-1.0), 1e-12);
    EXPECT_DOUBLE_EQ(atlas::statistics::gamma_pdf(-1.0, 2.0, 1.0), 0.0);
    EXPECT_NEAR(atlas::statistics::gamma_pdf(0.0, 1.0, 3.0), 3.0, 1e-12);
    EXPECT_NEAR(atlas::statistics::gamma_cdf(1.0, 2.0, 1.0), 1.0 - 2.0 * std::exp(-1.0),
                1e-11);
    for (double x : {0.1, 0.5, 1.0, 2.0, 5.0}) {
        EXPECT_NEAR(atlas::statistics::gamma_cdf(x, 1.0, 3.0),
                    atlas::statistics::exponential_cdf(x, 3.0), 1e-11);
    }
    EXPECT_NEAR(atlas::statistics::gamma_cdf(5.0, 0.5, 2.0),
                std::erf(std::sqrt(10.0)), 1e-10);
}

TEST(Distributions, ValidatesParameters) {
    EXPECT_THROW(atlas::statistics::normal_pdf(std::numeric_limits<double>::quiet_NaN()), AtlasError);
    EXPECT_THROW(atlas::statistics::normal_cdf(0.0, 0.0, 0.0), AtlasError);
    EXPECT_THROW(atlas::statistics::normal_quantile(0.0), AtlasError);
    EXPECT_THROW(atlas::statistics::normal_quantile(1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::normal_quantile(-0.5), AtlasError);
    EXPECT_THROW(atlas::statistics::uniform_pdf(0.0, 2.0, 2.0), AtlasError);
    EXPECT_THROW(atlas::statistics::uniform_cdf(0.0, 2.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::uniform_quantile(1.5, 0.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::exponential_pdf(0.0, 0.0), AtlasError);
    EXPECT_THROW(atlas::statistics::exponential_cdf(0.0, -1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::exponential_quantile(1.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::binomial_pmf(0, -1, 0.5), AtlasError);
    EXPECT_THROW(atlas::statistics::binomial_pmf(0, 5, 1.5), AtlasError);
    EXPECT_THROW(atlas::statistics::binomial_cdf(0, -1, 0.5), AtlasError);
    EXPECT_THROW(atlas::statistics::poisson_pmf(0, -1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::poisson_cdf(0, -1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::beta_pdf(0.5, 0.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::beta_cdf(0.5, 1.0, -1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::gamma_pdf(1.0, 0.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::statistics::gamma_cdf(1.0, 1.0, 0.0), AtlasError);
}

}  // namespace
