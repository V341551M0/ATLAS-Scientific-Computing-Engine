#include "atlas/statistics/distributions.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::statistics {

namespace {

constexpr int max_iterations = 1000;
constexpr double epsilon = 3.0e-14;
constexpr double tiny = 1.0e-300;

void require_finite(double value, const char* name, const char* context) {
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be finite", context);
    }
}

void require_positive(double value, const char* name, const char* context) {
    require_finite(value, name, context);
    if (!(value > 0.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be positive", context);
    }
}

void require_probability(double probability, bool inclusive_one, const char* context) {
    require_finite(probability, "probability", context);
    const double lower = 0.0;
    const double upper = 1.0;
    if (probability < lower || (inclusive_one ? probability > upper : probability >= upper)) {
        throw core::AtlasError(
            core::ErrorCode::invalid_argument,
            inclusive_one ? "probability must lie in [0, 1]" : "probability must lie in [0, 1)",
            context);
    }
}

double regularized_gamma_series(double shape, double x) {
    double ap = shape;
    double sum = 1.0 / shape;
    double delta = sum;
    for (int n = 1; n <= max_iterations; ++n) {
        ap += 1.0;
        delta *= x / ap;
        sum += delta;
        if (std::abs(delta) < std::abs(sum) * epsilon) {
            break;
        }
    }
    const double log_factor = -x + shape * std::log(x) - std::lgamma(shape);
    return sum * std::exp(log_factor);
}

double regularized_gamma_continued_fraction(double shape, double x) {
    double b = x + 1.0 - shape;
    double c = 1.0 / tiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= max_iterations; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - shape);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < tiny) {
            d = tiny;
        }
        c = b + an / c;
        if (std::abs(c) < tiny) {
            c = tiny;
        }
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) < epsilon) {
            break;
        }
    }
    const double log_factor = -x + shape * std::log(x) - std::lgamma(shape);
    return std::exp(log_factor) * h;
}

double regularized_incomplete_beta_continued_fraction(double a, double b, double x) {
    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < tiny) {
        d = tiny;
    }
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= max_iterations; ++m) {
        const int m2 = 2 * m;
        double aa = static_cast<double>(m) * (b - static_cast<double>(m)) * x /
                    ((qam + static_cast<double>(m2)) * (a + static_cast<double>(m2)));
        d = 1.0 + aa * d;
        if (std::abs(d) < tiny) {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if (std::abs(c) < tiny) {
            c = tiny;
        }
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + static_cast<double>(m)) * (qab + static_cast<double>(m)) * x /
             ((a + static_cast<double>(m2)) * (qap + static_cast<double>(m2)));
        d = 1.0 + aa * d;
        if (std::abs(d) < tiny) {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if (std::abs(c) < tiny) {
            c = tiny;
        }
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) < epsilon) {
            break;
        }
    }
    return h;
}

double regularized_incomplete_beta(double x, double a, double b) {
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= 1.0) {
        return 1.0;
    }
    const double log_factor = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                              a * std::log(x) + b * std::log1p(-x);
    const double factor = std::exp(log_factor);
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return factor * regularized_incomplete_beta_continued_fraction(a, b, x) / a;
    }
    return 1.0 -
           factor * regularized_incomplete_beta_continued_fraction(b, a, 1.0 - x) / b;
}

double finite_or_value(double value, const char* context) {
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "distribution evaluation produced a non-finite value", context);
    }
    return value;
}

}  // namespace

double normal_pdf(double x, double mean, double standard_deviation) {
    require_finite(x, "x", "normal_pdf");
    require_finite(mean, "mean", "normal_pdf");
    require_positive(standard_deviation, "standard_deviation", "normal_pdf");
    const double z = (x - mean) / standard_deviation;
    const double pi = std::numbers::pi_v<double>;
    return std::exp(-0.5 * z * z) / (standard_deviation * std::sqrt(2.0 * pi));
}

double normal_cdf(double x, double mean, double standard_deviation) {
    require_finite(x, "x", "normal_cdf");
    require_finite(mean, "mean", "normal_cdf");
    require_positive(standard_deviation, "standard_deviation", "normal_cdf");
    const double z = (x - mean) / (standard_deviation * std::numbers::sqrt2_v<double>);
    return 0.5 * std::erfc(-z);
}

double normal_quantile(double probability, double mean, double standard_deviation) {
    require_finite(probability, "probability", "normal_quantile");
    if (!(probability > 0.0 && probability < 1.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "probability must lie strictly in (0, 1)", "normal_quantile");
    }
    require_finite(mean, "mean", "normal_quantile");
    require_positive(standard_deviation, "standard_deviation", "normal_quantile");

    constexpr double a0 = -3.969683028665376e+01;
    constexpr double a1 = 2.209460984245205e+02;
    constexpr double a2 = -2.759285104469687e+02;
    constexpr double a3 = 1.383577518672690e+02;
    constexpr double a4 = -3.066479806614716e+01;
    constexpr double a5 = 2.506628277459239e+00;
    constexpr double b0 = -5.447609879822406e+01;
    constexpr double b1 = 1.615858368580409e+02;
    constexpr double b2 = -1.556989798598866e+02;
    constexpr double b3 = 6.680131188771972e+01;
    constexpr double b4 = -1.328068155288572e+01;
    constexpr double c0 = -7.784894002430293e-03;
    constexpr double c1 = -3.223964580411365e-01;
    constexpr double c2 = -2.400758277161838e+00;
    constexpr double c3 = -2.549732539343734e+00;
    constexpr double c4 = 4.374664141464968e+00;
    constexpr double c5 = 2.938163982698783e+00;
    constexpr double d0 = 7.784695709041462e-03;
    constexpr double d1 = 3.224671290700398e-01;
    constexpr double d2 = 2.445134137142996e+00;
    constexpr double d3 = 3.754408661907416e+00;

    constexpr double lower = 0.02425;
    constexpr double upper = 1.0 - lower;
    double value = 0.0;
    if (probability < lower) {
        const double q = std::sqrt(-2.0 * std::log(probability));
        value = (((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) /
                ((((d0 * q + d1) * q + d2) * q + d3) * q + 1.0);
    } else if (probability <= upper) {
        const double q = probability - 0.5;
        const double r = q * q;
        value = (((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5) * q /
                (((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + 1.0);
    } else {
        const double q = std::sqrt(-2.0 * std::log1p(-probability));
        value = -(((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) /
                ((((d0 * q + d1) * q + d2) * q + d3) * q + 1.0);
    }
    for (int iteration = 0; iteration < 2; ++iteration) {
        const double error = normal_cdf(value) - probability;
        const double pi = std::numbers::pi_v<double>;
        const double correction =
            error * std::sqrt(2.0 * pi) * std::exp(0.5 * value * value);
        value -= correction / (1.0 + 0.5 * value * correction);
    }
    return finite_or_value(mean + standard_deviation * value, "normal_quantile");
}

double uniform_pdf(double x, double a, double b) {
    require_finite(x, "x", "uniform_pdf");
    require_finite(a, "a", "uniform_pdf");
    require_finite(b, "b", "uniform_pdf");
    if (!(a < b)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "uniform bounds must satisfy a < b", "uniform_pdf");
    }
    return (x >= a && x <= b) ? 1.0 / (b - a) : 0.0;
}

double uniform_cdf(double x, double a, double b) {
    require_finite(x, "x", "uniform_cdf");
    require_finite(a, "a", "uniform_cdf");
    require_finite(b, "b", "uniform_cdf");
    if (!(a < b)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "uniform bounds must satisfy a < b", "uniform_cdf");
    }
    if (x <= a) {
        return 0.0;
    }
    if (x >= b) {
        return 1.0;
    }
    return (x - a) / (b - a);
}

double uniform_quantile(double probability, double a, double b) {
    require_probability(probability, true, "uniform_quantile");
    require_finite(a, "a", "uniform_quantile");
    require_finite(b, "b", "uniform_quantile");
    if (!(a < b)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "uniform bounds must satisfy a < b", "uniform_quantile");
    }
    return a + probability * (b - a);
}

double exponential_pdf(double x, double rate) {
    require_finite(x, "x", "exponential_pdf");
    require_positive(rate, "rate", "exponential_pdf");
    if (x < 0.0) {
        return 0.0;
    }
    return rate * std::exp(-rate * x);
}

double exponential_cdf(double x, double rate) {
    require_finite(x, "x", "exponential_cdf");
    require_positive(rate, "rate", "exponential_cdf");
    if (x <= 0.0) {
        return 0.0;
    }
    return -std::expm1(-rate * x);
}

double exponential_quantile(double probability, double rate) {
    require_probability(probability, false, "exponential_quantile");
    require_positive(rate, "rate", "exponential_quantile");
    return -std::log1p(-probability) / rate;
}

double binomial_pmf(int k, int n, double probability) {
    if (n < 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "trial count must be non-negative", "binomial_pmf");
    }
    require_probability(probability, true, "binomial_pmf");
    if (k < 0 || k > n) {
        return 0.0;
    }
    if (probability == 0.0) {
        return k == 0 ? 1.0 : 0.0;
    }
    if (probability == 1.0) {
        return k == n ? 1.0 : 0.0;
    }
    const double log_value = std::lgamma(static_cast<double>(n) + 1.0) -
                             std::lgamma(static_cast<double>(k) + 1.0) -
                             std::lgamma(static_cast<double>(n - k) + 1.0) +
                             static_cast<double>(k) * std::log(probability) +
                             static_cast<double>(n - k) * std::log1p(-probability);
    return finite_or_value(std::exp(log_value), "binomial_pmf");
}

double binomial_cdf(int k, int n, double probability) {
    if (n < 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "trial count must be non-negative", "binomial_cdf");
    }
    require_probability(probability, true, "binomial_cdf");
    if (k < 0) {
        return 0.0;
    }
    if (k >= n) {
        return 1.0;
    }
    double total = 0.0;
    for (int value = 0; value <= k; ++value) {
        total += binomial_pmf(value, n, probability);
    }
    return std::clamp(total, 0.0, 1.0);
}

double poisson_pmf(int k, double lambda) {
    require_finite(lambda, "lambda", "poisson_pmf");
    if (lambda < 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "rate must be non-negative", "poisson_pmf");
    }
    if (k < 0) {
        return 0.0;
    }
    if (lambda == 0.0) {
        return k == 0 ? 1.0 : 0.0;
    }
    const double log_value = -lambda + static_cast<double>(k) * std::log(lambda) -
                             std::lgamma(static_cast<double>(k) + 1.0);
    return finite_or_value(std::exp(log_value), "poisson_pmf");
}

double poisson_cdf(int k, double lambda) {
    require_finite(lambda, "lambda", "poisson_cdf");
    if (lambda < 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "rate must be non-negative", "poisson_cdf");
    }
    if (k < 0) {
        return 0.0;
    }
    double total = 0.0;
    for (int value = 0; value <= k; ++value) {
        total += poisson_pmf(value, lambda);
    }
    return std::clamp(total, 0.0, 1.0);
}

double beta_pdf(double x, double alpha, double beta) {
    require_finite(x, "x", "beta_pdf");
    require_positive(alpha, "alpha", "beta_pdf");
    require_positive(beta, "beta", "beta_pdf");
    if (x < 0.0 || x > 1.0) {
        return 0.0;
    }
    if (x == 0.0) {
        if (alpha == 1.0) {
            return beta;
        }
        return alpha > 1.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    if (x == 1.0) {
        if (beta == 1.0) {
            return alpha;
        }
        return beta > 1.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    const double log_value = (alpha - 1.0) * std::log(x) + (beta - 1.0) * std::log1p(-x) -
                             (std::lgamma(alpha) + std::lgamma(beta) -
                              std::lgamma(alpha + beta));
    return finite_or_value(std::exp(log_value), "beta_pdf");
}

double beta_cdf(double x, double alpha, double beta) {
    require_finite(x, "x", "beta_cdf");
    require_positive(alpha, "alpha", "beta_cdf");
    require_positive(beta, "beta", "beta_cdf");
    return finite_or_value(regularized_incomplete_beta(x, alpha, beta), "beta_cdf");
}

double gamma_pdf(double x, double shape, double rate) {
    require_finite(x, "x", "gamma_pdf");
    require_positive(shape, "shape", "gamma_pdf");
    require_positive(rate, "rate", "gamma_pdf");
    if (x < 0.0) {
        return 0.0;
    }
    if (x == 0.0) {
        if (shape == 1.0) {
            return rate;
        }
        return shape > 1.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    const double log_value = (shape - 1.0) * std::log(x) - rate * x +
                             shape * std::log(rate) - std::lgamma(shape);
    return finite_or_value(std::exp(log_value), "gamma_pdf");
}

double gamma_cdf(double x, double shape, double rate) {
    require_finite(x, "x", "gamma_cdf");
    require_positive(shape, "shape", "gamma_cdf");
    require_positive(rate, "rate", "gamma_cdf");
    if (x <= 0.0) {
        return 0.0;
    }
    const double scaled = rate * x;
    if (scaled < shape + 1.0) {
        return std::clamp(regularized_gamma_series(shape, scaled), 0.0, 1.0);
    }
    return std::clamp(1.0 - regularized_gamma_continued_fraction(shape, scaled), 0.0, 1.0);
}

}  // namespace atlas::statistics
