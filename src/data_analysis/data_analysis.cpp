#include "atlas/data_analysis/data_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>

#include "atlas/core/error.hpp"
#include "atlas/linear_algebra/decomposition.hpp"
#include "atlas/linear_algebra/matrix.hpp"
#include "atlas/linear_algebra/vector.hpp"
#include "atlas/numerical_methods/least_squares.hpp"

namespace atlas::data_analysis {

namespace {

std::string trim_copy(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return std::string(text.substr(first, last - first + 1));
}

std::vector<std::string> split_csv_line(const std::string& line, char delimiter) {
    std::vector<std::string> fields;
    std::string current;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char character = line[i];
        if (in_quotes) {
            if (character == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    current.push_back('"');
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                current.push_back(character);
            }
        } else if (character == '"' && trim_copy(current).empty()) {
            in_quotes = true;
            current.clear();
        } else if (character == delimiter) {
            fields.push_back(trim_copy(current));
            current.clear();
        } else {
            current.push_back(character);
        }
    }
    if (in_quotes) {
        throw core::AtlasError(core::ErrorCode::parse_error,
                               "unterminated quoted field in CSV input", "parse_csv");
    }
    fields.push_back(trim_copy(current));
    return fields;
}

double parse_csv_number(const std::string& field) {
    if (field.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    try {
        std::size_t consumed = 0;
        const double value = std::stod(field, &consumed);
        if (consumed != field.size()) {
            throw core::AtlasError(core::ErrorCode::parse_error,
                                   "invalid numeric CSV field: " + field, "parse_csv");
        }
        return value;
    } catch (const core::AtlasError&) {
        throw;
    } catch (const std::exception&) {
        throw core::AtlasError(core::ErrorCode::parse_error,
                               "invalid numeric CSV field: " + field, "parse_csv");
    }
}

void require_finite_or_missing(const std::vector<double>& values, const char* context) {
    for (double value : values) {
        if (!std::isfinite(value) && !std::isnan(value)) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "values must be finite or missing", context);
        }
    }
}

void require_finite_values(const std::vector<double>& values, const char* context) {
    if (values.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "values must not be empty", context);
    }
    for (double value : values) {
        if (!std::isfinite(value)) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "values must be finite", context);
        }
    }
}

void extract_valid_pairs(const std::vector<double>& x, const std::vector<double>& y,
                         std::vector<double>& valid_x, std::vector<double>& valid_y,
                         const char* context) {
    if (x.size() != y.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "x and y must have equal size", context);
    }
    valid_x.clear();
    valid_y.clear();
    valid_x.reserve(x.size());
    valid_y.reserve(y.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (std::isnan(x[i]) || std::isnan(y[i])) {
            continue;
        }
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "values must be finite or missing", context);
        }
        valid_x.push_back(x[i]);
        valid_y.push_back(y[i]);
    }
}

double pearson_from_valid(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() < 2) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double mean_x =
        std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
    const double mean_y =
        std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(y.size());
    double sum_xx = 0.0;
    double sum_yy = 0.0;
    double sum_xy = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double dx = x[i] - mean_x;
        const double dy = y[i] - mean_y;
        sum_xx += dx * dx;
        sum_yy += dy * dy;
        sum_xy += dx * dy;
    }
    if (sum_xx <= 0.0 || sum_yy <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::clamp(sum_xy / std::sqrt(sum_xx * sum_yy), -1.0, 1.0);
}

std::vector<double> average_ranks(const std::vector<double>& values) {
    const auto count = values.size();
    std::vector<std::size_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
        return values[lhs] < values[rhs];
    });
    std::vector<double> ranks(count, 0.0);
    std::size_t index = 0;
    while (index < count) {
        std::size_t end = index + 1;
        while (end < count && values[order[end]] == values[order[index]]) {
            ++end;
        }
        const double average_rank =
            (static_cast<double>(index + 1) + static_cast<double>(end)) / 2.0;
        for (std::size_t position = index; position < end; ++position) {
            ranks[order[position]] = average_rank;
        }
        index = end;
    }
    return ranks;
}

double quantile_sorted(const std::vector<double>& sorted, double probability) {
    if (sorted.size() == 1) {
        return sorted.front();
    }
    const double position =
        probability * static_cast<double>(sorted.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower);
    return sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction;
}

}  // namespace

std::vector<double> Dataset::column(std::size_t index) const {
    if (index >= headers.size()) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "column index is out of range", "Dataset::column");
    }
    std::vector<double> values;
    values.reserve(rows.size());
    for (const auto& row : rows) {
        if (row.size() != headers.size()) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "dataset rows must match the header count",
                                   "Dataset::column");
        }
        values.push_back(row[index]);
    }
    return values;
}

Dataset parse_csv(const std::string& text, bool has_header, char delimiter) {
    constexpr const char* context = "parse_csv";
    if (delimiter == '\0' || delimiter == '\n' || delimiter == '\r' || delimiter == '"') {
        throw core::AtlasError(core::ErrorCode::invalid_argument, "invalid CSV delimiter",
                               context);
    }
    Dataset dataset;
    std::istringstream stream(text);
    std::string line;
    bool first_content = true;
    std::size_t expected_columns = 0;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (trim_copy(line).empty()) {
            continue;
        }
        const std::vector<std::string> fields = split_csv_line(line, delimiter);
        if (first_content) {
            expected_columns = fields.size();
            if (has_header) {
                dataset.headers = fields;
                first_content = false;
                continue;
            }
            dataset.headers.resize(expected_columns);
            for (std::size_t i = 0; i < expected_columns; ++i) {
                dataset.headers[i] = "Column_" + std::to_string(i);
            }
            first_content = false;
        }
        if (fields.size() != expected_columns) {
            throw core::AtlasError(core::ErrorCode::parse_error,
                                   "inconsistent column count in CSV input", context);
        }
        std::vector<double> row;
        row.reserve(expected_columns);
        for (const std::string& field : fields) {
            row.push_back(parse_csv_number(field));
        }
        dataset.rows.push_back(std::move(row));
    }
    return dataset;
}

Dataset load_csv(const std::string& path, bool has_header, char delimiter) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw core::AtlasError(core::ErrorCode::io_error, "unable to open CSV file: " + path,
                               "load_csv");
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    if (!input.good() && !input.eof()) {
        throw core::AtlasError(core::ErrorCode::io_error, "failed to read CSV file: " + path,
                               "load_csv");
    }
    return parse_csv(buffer.str(), has_header, delimiter);
}

void validate_dataset(const Dataset& dataset) {
    for (const auto& row : dataset.rows) {
        if (row.size() != dataset.headers.size()) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "dataset rows must match the header count",
                                   "validate_dataset");
        }
        for (double value : row) {
            if (!std::isfinite(value) && !std::isnan(value)) {
                throw core::AtlasError(core::ErrorCode::invalid_argument,
                                       "dataset values must be finite or missing",
                                       "validate_dataset");
            }
        }
    }
}

MissingDataSummary missing_summary(const Dataset& dataset) {
    validate_dataset(dataset);
    MissingDataSummary summary;
    summary.missing_per_column.assign(dataset.headers.size(), 0);
    for (const auto& row : dataset.rows) {
        for (std::size_t j = 0; j < row.size(); ++j) {
            ++summary.total_values;
            if (std::isnan(row[j])) {
                ++summary.missing_values;
                ++summary.missing_per_column[j];
            }
        }
    }
    return summary;
}

std::size_t count_missing(const std::vector<double>& values) {
    require_finite_or_missing(values, "count_missing");
    return static_cast<std::size_t>(
        std::count_if(values.begin(), values.end(), [](double value) { return std::isnan(value); }));
}

std::vector<double> drop_missing(const std::vector<double>& values) {
    require_finite_or_missing(values, "drop_missing");
    std::vector<double> result;
    result.reserve(values.size());
    for (double value : values) {
        if (!std::isnan(value)) {
            result.push_back(value);
        }
    }
    return result;
}

std::vector<double> fill_missing(const std::vector<double>& values, double replacement) {
    if (!std::isfinite(replacement)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "replacement value must be finite", "fill_missing");
    }
    require_finite_or_missing(values, "fill_missing");
    std::vector<double> result = values;
    for (double& value : result) {
        if (std::isnan(value)) {
            value = replacement;
        }
    }
    return result;
}

std::vector<double> fill_missing_mean(const std::vector<double>& values) {
    require_finite_or_missing(values, "fill_missing_mean");
    const std::vector<double> present = drop_missing(values);
    if (present.empty()) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "cannot fill missing values without observations",
                               "fill_missing_mean");
    }
    const double mean =
        std::accumulate(present.begin(), present.end(), 0.0) /
        static_cast<double>(present.size());
    return fill_missing(values, mean);
}

std::vector<double> fill_missing_median(const std::vector<double>& values) {
    require_finite_or_missing(values, "fill_missing_median");
    std::vector<double> present = drop_missing(values);
    if (present.empty()) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "cannot fill missing values without observations",
                               "fill_missing_median");
    }
    std::sort(present.begin(), present.end());
    const auto count = present.size();
    const double median =
        count % 2 == 0 ? (present[count / 2 - 1] + present[count / 2]) / 2.0
                       : present[count / 2];
    return fill_missing(values, median);
}

Dataset drop_missing_rows(const Dataset& dataset) {
    validate_dataset(dataset);
    Dataset result;
    result.headers = dataset.headers;
    for (const auto& row : dataset.rows) {
        if (std::none_of(row.begin(), row.end(),
                         [](double value) { return std::isnan(value); })) {
            result.rows.push_back(row);
        }
    }
    return result;
}

std::vector<double> min_max_normalize(const std::vector<double>& values) {
    require_finite_values(values, "min_max_normalize");
    const auto [minimum, maximum] = std::minmax_element(values.begin(), values.end());
    const double range = *maximum - *minimum;
    if (range <= 0.0) {
        return std::vector<double>(values.size(), 0.0);
    }
    std::vector<double> result;
    result.reserve(values.size());
    for (double value : values) {
        result.push_back((value - *minimum) / range);
    }
    return result;
}

std::vector<double> z_score_standardize(const std::vector<double>& values, bool sample) {
    require_finite_values(values, "z_score_standardize");
    const double mean =
        std::accumulate(values.begin(), values.end(), 0.0) /
        static_cast<double>(values.size());
    double sum = 0.0;
    for (double value : values) {
        const double difference = value - mean;
        sum += difference * difference;
    }
    const double denominator =
        sample ? (values.size() > 1 ? static_cast<double>(values.size() - 1) : 0.0)
               : static_cast<double>(values.size());
    const double standard_deviation =
        denominator > 0.0 ? std::sqrt(sum / denominator) : 0.0;
    if (!(standard_deviation > 0.0)) {
        return std::vector<double>(values.size(), 0.0);
    }
    std::vector<double> result;
    result.reserve(values.size());
    for (double value : values) {
        result.push_back((value - mean) / standard_deviation);
    }
    return result;
}

std::vector<std::size_t> detect_outliers_iqr(const std::vector<double>& values,
                                             double multiplier) {
    constexpr const char* context = "detect_outliers_iqr";
    if (!std::isfinite(multiplier) || multiplier <= 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "IQR multiplier must be positive and finite", context);
    }
    require_finite_or_missing(values, context);
    std::vector<double> sorted;
    for (double value : values) {
        if (!std::isnan(value)) {
            sorted.push_back(value);
        }
    }
    if (sorted.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "outlier detection requires finite observations", context);
    }
    std::sort(sorted.begin(), sorted.end());
    const double q1 = quantile_sorted(sorted, 0.25);
    const double q3 = quantile_sorted(sorted, 0.75);
    const double iqr = q3 - q1;
    const double lower = q1 - multiplier * iqr;
    const double upper = q3 + multiplier * iqr;
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isnan(values[i]) && (values[i] < lower || values[i] > upper)) {
            indices.push_back(i);
        }
    }
    return indices;
}

std::vector<std::size_t> detect_outliers_zscore(const std::vector<double>& values,
                                                double threshold) {
    constexpr const char* context = "detect_outliers_zscore";
    if (!std::isfinite(threshold) || threshold <= 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "z-score threshold must be positive and finite", context);
    }
    require_finite_or_missing(values, context);
    std::vector<double> present;
    for (double value : values) {
        if (!std::isnan(value)) {
            present.push_back(value);
        }
    }
    if (present.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "outlier detection requires finite observations", context);
    }
    const double mean =
        std::accumulate(present.begin(), present.end(), 0.0) /
        static_cast<double>(present.size());
    double sum = 0.0;
    for (double value : present) {
        const double difference = value - mean;
        sum += difference * difference;
    }
    const double standard_deviation =
        std::sqrt(sum / static_cast<double>(present.size()));
    if (!(standard_deviation > 0.0)) {
        return {};
    }
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (std::isnan(values[i])) {
            continue;
        }
        if (std::abs((values[i] - mean) / standard_deviation) > threshold) {
            indices.push_back(i);
        }
    }
    return indices;
}

LinearRegressionResult linear_regression(const std::vector<double>& x,
                                         const std::vector<double>& y) {
    constexpr const char* context = "linear_regression";
    std::vector<double> valid_x;
    std::vector<double> valid_y;
    extract_valid_pairs(x, y, valid_x, valid_y, context);
    if (valid_x.size() < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "linear regression requires at least two valid observations",
                               context);
    }
    const double mean_x =
        std::accumulate(valid_x.begin(), valid_x.end(), 0.0) /
        static_cast<double>(valid_x.size());
    const double mean_y =
        std::accumulate(valid_y.begin(), valid_y.end(), 0.0) /
        static_cast<double>(valid_y.size());
    double sum_xx = 0.0;
    double sum_yy = 0.0;
    double sum_xy = 0.0;
    for (std::size_t i = 0; i < valid_x.size(); ++i) {
        const double dx = valid_x[i] - mean_x;
        const double dy = valid_y[i] - mean_y;
        sum_xx += dx * dx;
        sum_yy += dy * dy;
        sum_xy += dx * dy;
    }
    if (!(sum_xx > 0.0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "linear regression is undefined for constant x", context);
    }
    LinearRegressionResult result;
    result.slope = sum_xy / sum_xx;
    result.intercept = mean_y - result.slope * mean_x;
    if (sum_yy > 0.0) {
        result.correlation = std::clamp(sum_xy / std::sqrt(sum_xx * sum_yy), -1.0, 1.0);
        result.r_squared = result.correlation * result.correlation;
    } else {
        result.correlation = 0.0;
        result.r_squared = 1.0;
    }
    return result;
}

std::vector<double> polynomial_regression(const std::vector<double>& x,
                                          const std::vector<double>& y, int degree) {
    constexpr const char* context = "polynomial_regression";
    if (degree < 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "polynomial degree must be non-negative", context);
    }
    std::vector<double> valid_x;
    std::vector<double> valid_y;
    extract_valid_pairs(x, y, valid_x, valid_y, context);
    if (valid_x.size() < static_cast<std::size_t>(degree) + 1) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "not enough valid observations for the requested degree",
                               context);
    }
    const linear_algebra::Vector coefficients = numerical_methods::polynomial_least_squares(
        linear_algebra::Vector(valid_x), linear_algebra::Vector(valid_y), degree);
    return coefficients.storage();
}

double pairwise_pearson_correlation(const std::vector<double>& x,
                                    const std::vector<double>& y) {
    constexpr const char* context = "pairwise_pearson_correlation";
    std::vector<double> valid_x;
    std::vector<double> valid_y;
    extract_valid_pairs(x, y, valid_x, valid_y, context);
    return pearson_from_valid(valid_x, valid_y);
}

double pairwise_spearman_correlation(const std::vector<double>& x,
                                     const std::vector<double>& y) {
    constexpr const char* context = "pairwise_spearman_correlation";
    std::vector<double> valid_x;
    std::vector<double> valid_y;
    extract_valid_pairs(x, y, valid_x, valid_y, context);
    if (valid_x.size() < 2) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return pearson_from_valid(average_ranks(valid_x), average_ranks(valid_y));
}

std::vector<std::vector<double>> correlation_matrix(
    const std::vector<std::vector<double>>& columns, bool use_spearman) {
    constexpr const char* context = "correlation_matrix";
    const auto count = columns.size();
    if (count == 0) {
        return {};
    }
    const std::size_t rows = columns.front().size();
    for (const auto& column : columns) {
        if (column.size() != rows) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "all columns must have equal length", context);
        }
        require_finite_or_missing(column, context);
    }
    std::vector<std::vector<double>> matrix(count, std::vector<double>(count,
                                                                        std::numeric_limits<double>::quiet_NaN()));
    for (std::size_t i = 0; i < count; ++i) {
        matrix[i][i] = 1.0;
        for (std::size_t j = i + 1; j < count; ++j) {
            const double correlation =
                use_spearman ? pairwise_spearman_correlation(columns[i], columns[j])
                             : pairwise_pearson_correlation(columns[i], columns[j]);
            matrix[i][j] = correlation;
            matrix[j][i] = correlation;
        }
    }
    return matrix;
}

PcaResult principal_component_analysis(const std::vector<std::vector<double>>& data,
                                       std::size_t components) {
    constexpr const char* context = "principal_component_analysis";
    if (data.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "PCA data must not be empty", context);
    }
    if (data.size() < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "PCA requires at least two samples", context);
    }
    const std::size_t features = data.front().size();
    if (features == 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "PCA data must have at least one feature", context);
    }
    for (const auto& row : data) {
        if (row.size() != features) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "all PCA samples must have the same feature count", context);
        }
        for (double value : row) {
            if (!std::isfinite(value)) {
                throw core::AtlasError(core::ErrorCode::invalid_argument,
                                       "PCA values must be finite", context);
            }
        }
    }
    if (components == 0) {
        components = features;
    }
    if (components > features) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "requested components exceed feature count", context);
    }
    const auto samples = data.size();
    std::vector<double> means(features, 0.0);
    for (const auto& row : data) {
        for (std::size_t j = 0; j < features; ++j) {
            means[j] += row[j];
        }
    }
    for (double& mean : means) {
        mean /= static_cast<double>(samples);
    }
    linear_algebra::Matrix covariance(features, features, 0.0);
    for (std::size_t p = 0; p < features; ++p) {
        for (std::size_t q = p; q < features; ++q) {
            double sum = 0.0;
            for (const auto& row : data) {
                sum += (row[p] - means[p]) * (row[q] - means[q]);
            }
            const double value = sum / static_cast<double>(samples - 1);
            covariance(p, q) = value;
            covariance(q, p) = value;
        }
    }
    const auto eigen = linear_algebra::symmetric_eigen(covariance);
    double total_variance = 0.0;
    for (std::size_t i = 0; i < features; ++i) {
        total_variance += std::max(0.0, eigen.eigenvalues[i]);
    }
    PcaResult result;
    result.explained_variance.resize(components);
    result.explained_variance_ratio.resize(components);
    result.components.assign(components, std::vector<double>(features, 0.0));
    result.transformed.assign(samples, std::vector<double>(components, 0.0));
    for (std::size_t component = 0; component < components; ++component) {
        const std::size_t index = features - 1 - component;
        const double variance = std::max(0.0, eigen.eigenvalues[index]);
        result.explained_variance[component] = variance;
        result.explained_variance_ratio[component] =
            total_variance > 0.0 ? variance / total_variance : 0.0;
        std::vector<double> direction(features, 0.0);
        for (std::size_t j = 0; j < features; ++j) {
            direction[j] = eigen.eigenvectors(j, index);
        }
        for (double value : direction) {
            if (std::abs(value) > 1e-12) {
                if (value < 0.0) {
                    for (double& entry : direction) {
                        entry = -entry;
                    }
                }
                break;
            }
        }
        result.components[component] = direction;
        for (std::size_t sample = 0; sample < samples; ++sample) {
            double score = 0.0;
            for (std::size_t j = 0; j < features; ++j) {
                score += (data[sample][j] - means[j]) * direction[j];
            }
            result.transformed[sample][component] = score;
        }
    }
    return result;
}

}  // namespace atlas::data_analysis
