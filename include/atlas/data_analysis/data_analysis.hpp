#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace atlas::data_analysis {

struct Dataset {
    std::vector<std::string> headers;
    std::vector<std::vector<double>> rows;

    std::size_t row_count() const noexcept { return rows.size(); }
    std::size_t column_count() const noexcept { return headers.size(); }
    std::vector<double> column(std::size_t index) const;
};

Dataset parse_csv(const std::string& text, bool has_header = true, char delimiter = ',');
Dataset load_csv(const std::string& path, bool has_header = true, char delimiter = ',');

struct MissingDataSummary {
    std::size_t total_values{0};
    std::size_t missing_values{0};
    std::vector<std::size_t> missing_per_column;
};

void validate_dataset(const Dataset& dataset);
MissingDataSummary missing_summary(const Dataset& dataset);

std::size_t count_missing(const std::vector<double>& values);
std::vector<double> drop_missing(const std::vector<double>& values);
std::vector<double> fill_missing(const std::vector<double>& values, double replacement);
std::vector<double> fill_missing_mean(const std::vector<double>& values);
std::vector<double> fill_missing_median(const std::vector<double>& values);
Dataset drop_missing_rows(const Dataset& dataset);

std::vector<double> min_max_normalize(const std::vector<double>& values);
std::vector<double> z_score_standardize(const std::vector<double>& values,
                                        bool sample = false);

std::vector<std::size_t> detect_outliers_iqr(const std::vector<double>& values,
                                             double multiplier = 1.5);
std::vector<std::size_t> detect_outliers_zscore(const std::vector<double>& values,
                                                double threshold = 3.0);

struct LinearRegressionResult {
    double slope{0.0};
    double intercept{0.0};
    double correlation{0.0};
    double r_squared{0.0};
};

LinearRegressionResult linear_regression(const std::vector<double>& x,
                                         const std::vector<double>& y);

std::vector<double> polynomial_regression(const std::vector<double>& x,
                                          const std::vector<double>& y, int degree);

double pairwise_pearson_correlation(const std::vector<double>& x,
                                    const std::vector<double>& y);
double pairwise_spearman_correlation(const std::vector<double>& x,
                                     const std::vector<double>& y);
std::vector<std::vector<double>> correlation_matrix(
    const std::vector<std::vector<double>>& columns, bool use_spearman = false);

struct PcaResult {
    std::vector<double> explained_variance;
    std::vector<double> explained_variance_ratio;
    std::vector<std::vector<double>> components;
    std::vector<std::vector<double>> transformed;
};

PcaResult principal_component_analysis(const std::vector<std::vector<double>>& data,
                                       std::size_t components = 0);

}  // namespace atlas::data_analysis
