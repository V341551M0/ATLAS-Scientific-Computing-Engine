#include "atlas/benchmark/benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unistd.h>
#include <sys/resource.h>

#include "atlas/core/error.hpp"

namespace atlas::benchmark {

namespace {

void validate_measurement(const BenchmarkMeasurement& measurement, const char* context) {
    if (measurement.iterations <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "measurement iterations must be positive", context);
    }
    const double values[] = {measurement.total_seconds,
                             measurement.mean_seconds,
                             measurement.median_seconds,
                             measurement.minimum_seconds,
                             measurement.maximum_seconds,
                             measurement.standard_deviation_seconds};
    for (double value : values) {
        if (!std::isfinite(value) || value < 0.0) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "measurement values must be finite and non-negative", context);
        }
    }
}

}  // namespace

BenchmarkMeasurement measure_execution_time(const BenchmarkFunction& function,
                                            const BenchmarkConfig& config) {
    constexpr const char* context = "measure_execution_time";
    if (!function) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "benchmark function must be callable", context);
    }
    if (config.warmup_iterations < 0 || config.repetitions <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "benchmark repetitions must be positive and warmup non-negative",
                               context);
    }
    for (int i = 0; i < config.warmup_iterations; ++i) {
        function();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(config.repetitions));
    for (int i = 0; i < config.repetitions; ++i) {
        const auto start = std::chrono::steady_clock::now();
        function();
        const auto end = std::chrono::steady_clock::now();
        const std::chrono::duration<double> elapsed = end - start;
        samples.push_back(elapsed.count());
    }
    const double total =
        std::accumulate(samples.begin(), samples.end(), 0.0);
    const double mean = total / static_cast<double>(samples.size());
    std::sort(samples.begin(), samples.end());
    const auto count = samples.size();
    const double median =
        count % 2 == 0 ? (samples[count / 2 - 1] + samples[count / 2]) / 2.0
                       : samples[count / 2];
    double squared_deviation = 0.0;
    for (double sample : samples) {
        const double difference = sample - mean;
        squared_deviation += difference * difference;
    }
    BenchmarkMeasurement measurement;
    measurement.total_seconds = total;
    measurement.mean_seconds = mean;
    measurement.median_seconds = median;
    measurement.minimum_seconds = samples.front();
    measurement.maximum_seconds = samples.back();
    measurement.standard_deviation_seconds =
        std::sqrt(squared_deviation / static_cast<double>(samples.size()));
    measurement.iterations = config.repetitions;
    return measurement;
}

MemoryUsage measure_memory_usage() {
    MemoryUsage usage;
    std::ifstream statm("/proc/self/statm");
    if (statm) {
        std::size_t size_pages = 0;
        std::size_t resident_pages = 0;
        if (statm >> size_pages >> resident_pages) {
            static_cast<void>(size_pages);
            const long page_size = ::sysconf(_SC_PAGESIZE);
            if (page_size > 0) {
                usage.current_bytes =
                    resident_pages * static_cast<std::size_t>(page_size);
            }
        }
    }
    struct rusage resource_usage {};
    if (::getrusage(RUSAGE_SELF, &resource_usage) == 0) {
        usage.peak_bytes = static_cast<std::size_t>(resource_usage.ru_maxrss) * 1024U;
    }
    if (usage.current_bytes == 0) {
        usage.current_bytes = usage.peak_bytes;
    }
    return usage;
}

BenchmarkResult run_benchmark(const std::string& name, const BenchmarkFunction& function,
                              const BenchmarkConfig& config) {
    if (name.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "benchmark name must not be empty", "run_benchmark");
    }
    BenchmarkResult result;
    result.name = name;
    result.timing = measure_execution_time(function, config);
    result.memory = measure_memory_usage();
    return result;
}

AccuracyResult evaluate_accuracy(double approximation, double reference) {
    constexpr const char* context = "evaluate_accuracy";
    if (!std::isfinite(approximation) || !std::isfinite(reference)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "approximation and reference must be finite", context);
    }
    AccuracyResult result;
    result.absolute_error = std::abs(approximation - reference);
    if (reference == 0.0) {
        result.relative_error =
            result.absolute_error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    } else {
        result.relative_error = result.absolute_error / std::abs(reference);
    }
    result.percent_error = result.relative_error * 100.0;
    return result;
}

ComplexityEstimate estimate_complexity(const std::vector<std::size_t>& sizes,
                                       const std::vector<double>& times) {
    constexpr const char* context = "estimate_complexity";
    if (sizes.size() != times.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "sizes and times must have equal length", context);
    }
    if (sizes.size() < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "complexity estimation requires at least two points", context);
    }
    std::vector<double> log_sizes;
    std::vector<double> log_times;
    log_sizes.reserve(sizes.size());
    log_times.reserve(times.size());
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] == 0) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "sizes must be positive", context);
        }
        if (!std::isfinite(times[i]) || times[i] <= 0.0) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "times must be finite and positive", context);
        }
        log_sizes.push_back(std::log(static_cast<double>(sizes[i])));
        log_times.push_back(std::log(times[i]));
    }
    const double mean_x =
        std::accumulate(log_sizes.begin(), log_sizes.end(), 0.0) /
        static_cast<double>(log_sizes.size());
    const double mean_y =
        std::accumulate(log_times.begin(), log_times.end(), 0.0) /
        static_cast<double>(log_times.size());
    double sum_xx = 0.0;
    double sum_yy = 0.0;
    double sum_xy = 0.0;
    for (std::size_t i = 0; i < log_sizes.size(); ++i) {
        const double dx = log_sizes[i] - mean_x;
        const double dy = log_times[i] - mean_y;
        sum_xx += dx * dx;
        sum_yy += dy * dy;
        sum_xy += dx * dy;
    }
    if (!(sum_xx > 0.0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "sizes must vary to estimate complexity", context);
    }
    ComplexityEstimate estimate;
    estimate.exponent = sum_xy / sum_xx;
    estimate.coefficient = std::exp(mean_y - estimate.exponent * mean_x);
    estimate.r_squared =
        sum_yy > 0.0 ? (sum_xy * sum_xy) / (sum_xx * sum_yy) : 1.0;
    return estimate;
}

ComparisonResult compare_execution_time(const BenchmarkMeasurement& baseline,
                                        const BenchmarkMeasurement& candidate) {
    constexpr const char* context = "compare_execution_time";
    validate_measurement(baseline, context);
    validate_measurement(candidate, context);
    if (!(baseline.mean_seconds > 0.0) || !(candidate.mean_seconds > 0.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "mean execution times must be positive for comparison", context);
    }
    ComparisonResult result;
    result.baseline_mean_seconds = baseline.mean_seconds;
    result.candidate_mean_seconds = candidate.mean_seconds;
    result.speedup = baseline.mean_seconds / candidate.mean_seconds;
    result.candidate_faster = candidate.mean_seconds < baseline.mean_seconds;
    return result;
}

void BenchmarkHistory::record(const std::string& name, const BenchmarkMeasurement& measurement) {
    constexpr const char* context = "BenchmarkHistory::record";
    if (name.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "benchmark name must not be empty", context);
    }
    validate_measurement(measurement, context);
    entries_.push_back({name, measurement});
}

std::vector<BenchmarkHistoryEntry> BenchmarkHistory::entries_named(const std::string& name) const {
    std::vector<BenchmarkHistoryEntry> result;
    for (const auto& entry : entries_) {
        if (entry.name == name) {
            result.push_back(entry);
        }
    }
    return result;
}

std::optional<BenchmarkHistoryEntry> BenchmarkHistory::best(const std::string& name) const {
    std::optional<BenchmarkHistoryEntry> best_entry;
    for (const auto& entry : entries_) {
        if (entry.name != name) {
            continue;
        }
        if (!best_entry.has_value() ||
            entry.measurement.mean_seconds < best_entry->measurement.mean_seconds) {
            best_entry = entry;
        }
    }
    return best_entry;
}

}  // namespace atlas::benchmark
