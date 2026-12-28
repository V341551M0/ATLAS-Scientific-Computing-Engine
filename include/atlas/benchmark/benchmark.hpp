#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace atlas::benchmark {

struct BenchmarkConfig {
    int warmup_iterations{1};
    int repetitions{5};
};

struct BenchmarkMeasurement {
    double total_seconds{0.0};
    double mean_seconds{0.0};
    double median_seconds{0.0};
    double minimum_seconds{0.0};
    double maximum_seconds{0.0};
    double standard_deviation_seconds{0.0};
    int iterations{0};
};

using BenchmarkFunction = std::function<void()>;

struct MemoryUsage {
    std::size_t current_bytes{0};
    std::size_t peak_bytes{0};
};

struct BenchmarkResult {
    std::string name;
    BenchmarkMeasurement timing;
    MemoryUsage memory;
};

struct AccuracyResult {
    double absolute_error{0.0};
    double relative_error{0.0};
    double percent_error{0.0};
};

struct ComplexityEstimate {
    double exponent{0.0};
    double coefficient{0.0};
    double r_squared{0.0};
};

struct ComparisonResult {
    double baseline_mean_seconds{0.0};
    double candidate_mean_seconds{0.0};
    double speedup{0.0};
    bool candidate_faster{false};
};

struct BenchmarkHistoryEntry {
    std::string name;
    BenchmarkMeasurement measurement;
};

BenchmarkMeasurement measure_execution_time(const BenchmarkFunction& function,
                                            const BenchmarkConfig& config = {});
MemoryUsage measure_memory_usage();
BenchmarkResult run_benchmark(const std::string& name, const BenchmarkFunction& function,
                              const BenchmarkConfig& config = {});

AccuracyResult evaluate_accuracy(double approximation, double reference);
ComplexityEstimate estimate_complexity(const std::vector<std::size_t>& sizes,
                                       const std::vector<double>& times);
ComparisonResult compare_execution_time(const BenchmarkMeasurement& baseline,
                                        const BenchmarkMeasurement& candidate);

class BenchmarkHistory {
public:
    void record(const std::string& name, const BenchmarkMeasurement& measurement);
    const std::vector<BenchmarkHistoryEntry>& entries() const noexcept { return entries_; }
    std::vector<BenchmarkHistoryEntry> entries_named(const std::string& name) const;
    std::optional<BenchmarkHistoryEntry> best(const std::string& name) const;
    std::size_t size() const noexcept { return entries_.size(); }
    void clear() noexcept { entries_.clear(); }

private:
    std::vector<BenchmarkHistoryEntry> entries_;
};

}  // namespace atlas::benchmark
