#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atlas/benchmark/benchmark.hpp"
#include "atlas/core/error.hpp"

namespace {

using atlas::benchmark::BenchmarkConfig;
using atlas::benchmark::BenchmarkHistory;
using atlas::benchmark::BenchmarkMeasurement;
using atlas::core::AtlasError;

TEST(Benchmark, MeasuresExecutionTimeAndMemory) {
    volatile double sink = 0.0;
    const auto work = [&]() {
        double sum = 0.0;
        for (int i = 0; i < 100; ++i) {
            sum += static_cast<double>(i);
        }
        sink = sum;
    };
    BenchmarkConfig config;
    config.warmup_iterations = 1;
    config.repetitions = 5;
    const auto measurement = atlas::benchmark::measure_execution_time(work, config);
    EXPECT_EQ(measurement.iterations, 5);
    EXPECT_GE(measurement.total_seconds, 0.0);
    EXPECT_GE(measurement.mean_seconds, 0.0);
    EXPECT_LE(measurement.minimum_seconds, measurement.median_seconds);
    EXPECT_LE(measurement.median_seconds, measurement.maximum_seconds);
    EXPECT_NEAR(measurement.mean_seconds * 5.0, measurement.total_seconds, 1e-12);
    EXPECT_GE(measurement.standard_deviation_seconds, 0.0);

    const auto result = atlas::benchmark::run_benchmark("sum", work, config);
    EXPECT_EQ(result.name, "sum");
    EXPECT_EQ(result.timing.iterations, 5);
    EXPECT_GT(result.memory.peak_bytes, 0U);
    EXPECT_GT(result.memory.current_bytes, 0U);

    EXPECT_THROW(atlas::benchmark::measure_execution_time({}, config), AtlasError);
    config.repetitions = 0;
    EXPECT_THROW(atlas::benchmark::measure_execution_time(work, config), AtlasError);
    config.repetitions = 1;
    config.warmup_iterations = -1;
    EXPECT_THROW(atlas::benchmark::measure_execution_time(work, config), AtlasError);
    EXPECT_THROW(atlas::benchmark::run_benchmark("", work), AtlasError);
}

TEST(Benchmark, EvaluatesAccuracy) {
    const auto result = atlas::benchmark::evaluate_accuracy(3.14, 3.14159);
    EXPECT_NEAR(result.absolute_error, 0.00159, 1e-12);
    EXPECT_NEAR(result.relative_error, 0.00159 / 3.14159, 1e-12);
    EXPECT_NEAR(result.percent_error, 100.0 * 0.00159 / 3.14159, 1e-10);
    const auto exact = atlas::benchmark::evaluate_accuracy(2.0, 2.0);
    EXPECT_DOUBLE_EQ(exact.absolute_error, 0.0);
    EXPECT_DOUBLE_EQ(exact.relative_error, 0.0);
    const auto zero_reference = atlas::benchmark::evaluate_accuracy(1e-6, 0.0);
    EXPECT_DOUBLE_EQ(zero_reference.absolute_error, 1e-6);
    EXPECT_TRUE(std::isinf(zero_reference.relative_error));
    const auto zero_both = atlas::benchmark::evaluate_accuracy(0.0, 0.0);
    EXPECT_DOUBLE_EQ(zero_both.relative_error, 0.0);
    EXPECT_THROW(atlas::benchmark::evaluate_accuracy(
                     std::numeric_limits<double>::quiet_NaN(), 1.0),
                 AtlasError);
}

TEST(Benchmark, EstimatesComplexityAndComparesMeasurements) {
    const auto quadratic = atlas::benchmark::estimate_complexity(
        {1, 2, 4, 8}, {3.0, 12.0, 48.0, 192.0});
    EXPECT_NEAR(quadratic.exponent, 2.0, 1e-12);
    EXPECT_NEAR(quadratic.coefficient, 3.0, 1e-10);
    EXPECT_NEAR(quadratic.r_squared, 1.0, 1e-12);
    const auto linear = atlas::benchmark::estimate_complexity(
        {10, 20, 40, 80}, {5.0, 10.0, 20.0, 40.0});
    EXPECT_NEAR(linear.exponent, 1.0, 1e-12);
    EXPECT_NEAR(linear.coefficient, 0.5, 1e-10);
    EXPECT_THROW(atlas::benchmark::estimate_complexity({1, 2}, {1.0}), AtlasError);
    EXPECT_THROW(atlas::benchmark::estimate_complexity({1}, {1.0}), AtlasError);
    EXPECT_THROW(atlas::benchmark::estimate_complexity({1, 1}, {1.0, 2.0}), AtlasError);
    EXPECT_THROW(atlas::benchmark::estimate_complexity({0, 2}, {1.0, 2.0}), AtlasError);
    EXPECT_THROW(atlas::benchmark::estimate_complexity({1, 2}, {1.0, 0.0}), AtlasError);

    BenchmarkMeasurement baseline;
    baseline.mean_seconds = 2.0;
    baseline.iterations = 3;
    BenchmarkMeasurement candidate;
    candidate.mean_seconds = 1.0;
    candidate.iterations = 3;
    const auto comparison = atlas::benchmark::compare_execution_time(baseline, candidate);
    EXPECT_NEAR(comparison.speedup, 2.0, 1e-12);
    EXPECT_TRUE(comparison.candidate_faster);
    const auto slower = atlas::benchmark::compare_execution_time(candidate, baseline);
    EXPECT_NEAR(slower.speedup, 0.5, 1e-12);
    EXPECT_FALSE(slower.candidate_faster);
    BenchmarkMeasurement zero;
    zero.mean_seconds = 0.0;
    zero.iterations = 1;
    EXPECT_THROW(atlas::benchmark::compare_execution_time(baseline, zero), AtlasError);
}

TEST(Benchmark, TracksHistoryAndBestResult) {
    BenchmarkHistory history;
    EXPECT_TRUE(history.best("sort").has_value() == false);
    BenchmarkMeasurement slower;
    slower.mean_seconds = 0.003;
    slower.median_seconds = 0.003;
    slower.minimum_seconds = 0.002;
    slower.maximum_seconds = 0.004;
    slower.total_seconds = 0.009;
    slower.standard_deviation_seconds = 0.001;
    slower.iterations = 3;
    BenchmarkMeasurement faster = slower;
    faster.mean_seconds = 0.001;
    faster.median_seconds = 0.001;
    history.record("sort", slower);
    history.record("search", faster);
    history.record("sort", faster);
    EXPECT_EQ(history.size(), 3U);
    EXPECT_EQ(history.entries_named("sort").size(), 2U);
    const auto best = history.best("sort");
    ASSERT_TRUE(best.has_value());
    EXPECT_DOUBLE_EQ(best->measurement.mean_seconds, 0.001);
    EXPECT_FALSE(history.best("missing").has_value());
    EXPECT_THROW(history.record("", faster), AtlasError);
    BenchmarkMeasurement invalid;
    invalid.iterations = 0;
    EXPECT_THROW(history.record("bad", invalid), AtlasError);
    history.clear();
    EXPECT_TRUE(history.entries().empty());
}

}  // namespace
