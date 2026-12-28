#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/data_analysis/data_analysis.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::data_analysis::Dataset;

TEST(DataAnalysis, ParsesAndLoadsCsv) {
    const std::string text =
        "x,y\n"
        "1,2\n"
        "3,\n"
        "\n"
        "5,6\n";
    const Dataset dataset = atlas::data_analysis::parse_csv(text);
    ASSERT_EQ(dataset.headers, (std::vector<std::string>{"x", "y"}));
    ASSERT_EQ(dataset.row_count(), 3U);
    EXPECT_EQ(dataset.column_count(), 2U);
    EXPECT_DOUBLE_EQ(dataset.rows[0][0], 1.0);
    EXPECT_DOUBLE_EQ(dataset.rows[0][1], 2.0);
    EXPECT_TRUE(std::isnan(dataset.rows[1][1]));
    EXPECT_DOUBLE_EQ(dataset.rows[2][0], 5.0);
    EXPECT_EQ(dataset.column(0), (std::vector<double>{1.0, 3.0, 5.0}));
    EXPECT_THROW(dataset.column(2), AtlasError);

    const Dataset no_header = atlas::data_analysis::parse_csv("1;2\n3;4\n", false, ';');
    ASSERT_EQ(no_header.headers, (std::vector<std::string>{"Column_0", "Column_1"}));
    ASSERT_EQ(no_header.row_count(), 2U);
    EXPECT_DOUBLE_EQ(no_header.rows[1][1], 4.0);

    const Dataset quoted = atlas::data_analysis::parse_csv("\"first\",\"second\"\n1,\"2.5\"\n");
    ASSERT_EQ(quoted.headers, (std::vector<std::string>{"first", "second"}));
    EXPECT_DOUBLE_EQ(quoted.rows[0][1], 2.5);

    EXPECT_THROW(atlas::data_analysis::parse_csv("a,b\n1,2,3\n"), AtlasError);
    EXPECT_THROW(atlas::data_analysis::parse_csv("a,b\n1,not-a-number\n"), AtlasError);
    EXPECT_THROW(atlas::data_analysis::parse_csv("a\n\"unterminated\n"), AtlasError);
    EXPECT_THROW(atlas::data_analysis::parse_csv("1,2\n", true, '"'), AtlasError);
    EXPECT_TRUE(atlas::data_analysis::parse_csv("").rows.empty());
    EXPECT_TRUE(atlas::data_analysis::parse_csv("  \n\t\n").headers.empty());

    const auto path = std::filesystem::temp_directory_path() / "atlas_data_analysis_test.csv";
    {
        std::ofstream output(path);
        output << "x,y\n2,4\n3,6\n";
    }
    const Dataset loaded = atlas::data_analysis::load_csv(path.string());
    ASSERT_EQ(loaded.row_count(), 2U);
    EXPECT_DOUBLE_EQ(loaded.rows[1][1], 6.0);
    std::filesystem::remove(path);
    EXPECT_THROW(atlas::data_analysis::load_csv("/nonexistent/atlas_missing.csv"), AtlasError);
}

TEST(DataAnalysis, HandlesMissingDataAndValidation) {
    const std::vector<double> values{1.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 5.0};
    EXPECT_EQ(atlas::data_analysis::count_missing(values), 1U);
    EXPECT_EQ(atlas::data_analysis::drop_missing(values),
              (std::vector<double>{1.0, 3.0, 5.0}));
    EXPECT_EQ(atlas::data_analysis::fill_missing(values, 7.0),
              (std::vector<double>{1.0, 7.0, 3.0, 5.0}));
    EXPECT_EQ(atlas::data_analysis::fill_missing_mean(values),
              (std::vector<double>{1.0, 3.0, 3.0, 5.0}));
    EXPECT_EQ(atlas::data_analysis::fill_missing_median(values),
              (std::vector<double>{1.0, 3.0, 3.0, 5.0}));
    const std::vector<double> all_missing{
        2.0, std::numeric_limits<double>::quiet_NaN(), 4.0, 6.0};
    EXPECT_EQ(atlas::data_analysis::fill_missing_median(all_missing),
              (std::vector<double>{2.0, 4.0, 4.0, 6.0}));
    const std::vector<double> none{1.0, 2.0};
    EXPECT_DOUBLE_EQ(atlas::data_analysis::fill_missing_mean(none)[1], 2.0);
    EXPECT_THROW(atlas::data_analysis::fill_missing(values, std::numeric_limits<double>::infinity()),
                 AtlasError);
    const std::vector<double> all_nan(2, std::numeric_limits<double>::quiet_NaN());
    EXPECT_THROW(atlas::data_analysis::fill_missing_mean(all_nan), AtlasError);
    EXPECT_THROW(atlas::data_analysis::fill_missing_median(all_nan), AtlasError);
    const std::vector<double> has_infinity{1.0, std::numeric_limits<double>::infinity()};
    EXPECT_THROW(atlas::data_analysis::drop_missing(has_infinity), AtlasError);

    Dataset dataset;
    dataset.headers = {"a", "b"};
    dataset.rows = {{1.0, 2.0},
                    {std::numeric_limits<double>::quiet_NaN(), 4.0},
                    {5.0, std::numeric_limits<double>::quiet_NaN()}};
    const auto summary = atlas::data_analysis::missing_summary(dataset);
    EXPECT_EQ(summary.total_values, 6U);
    EXPECT_EQ(summary.missing_values, 2U);
    EXPECT_EQ(summary.missing_per_column, (std::vector<std::size_t>{1, 1}));
    const Dataset dropped = atlas::data_analysis::drop_missing_rows(dataset);
    ASSERT_EQ(dropped.row_count(), 1U);
    EXPECT_DOUBLE_EQ(dropped.rows[0][0], 1.0);
    dataset.rows.push_back({1.0});
    EXPECT_THROW(atlas::data_analysis::validate_dataset(dataset), AtlasError);
}

TEST(DataAnalysis, NormalizesStandardizesAndDetectsOutliers) {
    EXPECT_EQ(atlas::data_analysis::min_max_normalize({2.0, 4.0, 6.0}),
              (std::vector<double>{0.0, 0.5, 1.0}));
    EXPECT_EQ(atlas::data_analysis::min_max_normalize({3.0, 3.0}),
              (std::vector<double>{0.0, 0.0}));
    EXPECT_THROW(atlas::data_analysis::min_max_normalize({}), AtlasError);
    EXPECT_THROW(atlas::data_analysis::min_max_normalize(
                     {1.0, std::numeric_limits<double>::quiet_NaN()}),
                 AtlasError);

    const auto standardized = atlas::data_analysis::z_score_standardize({1.0, 2.0, 3.0, 4.0, 5.0});
    ASSERT_EQ(standardized.size(), 5U);
    EXPECT_NEAR(standardized[0], -std::sqrt(2.0), 1e-12);
    EXPECT_NEAR(standardized[2], 0.0, 1e-12);
    EXPECT_NEAR(standardized[4], std::sqrt(2.0), 1e-12);
    const auto sample_standardized =
        atlas::data_analysis::z_score_standardize({1.0, 2.0, 3.0, 4.0, 5.0}, true);
    EXPECT_NEAR(sample_standardized[4], 2.0 / std::sqrt(2.5), 1e-12);
    EXPECT_EQ(atlas::data_analysis::z_score_standardize({2.0, 2.0}),
              (std::vector<double>{0.0, 0.0}));

    EXPECT_EQ(atlas::data_analysis::detect_outliers_iqr({1.0, 2.0, 3.0, 4.0, 100.0}),
              (std::vector<std::size_t>{4}));
    const std::vector<double> with_missing{
        1.0, 2.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0, 100.0};
    EXPECT_EQ(atlas::data_analysis::detect_outliers_iqr(with_missing),
              (std::vector<std::size_t>{5}));
    EXPECT_EQ(atlas::data_analysis::detect_outliers_zscore({1.0, 1.0, 1.0, 1.0, 10.0}, 1.5),
              (std::vector<std::size_t>{4}));
    EXPECT_TRUE(atlas::data_analysis::detect_outliers_zscore({1.0, 1.0, 1.0}, 1.5).empty());
    EXPECT_THROW(atlas::data_analysis::detect_outliers_iqr({1.0}, 0.0), AtlasError);
    EXPECT_THROW(atlas::data_analysis::detect_outliers_zscore({1.0}, -1.0), AtlasError);
    EXPECT_THROW(atlas::data_analysis::detect_outliers_iqr(
                     {std::numeric_limits<double>::quiet_NaN()}),
                 AtlasError);
}

TEST(DataAnalysis, LinearAndPolynomialRegressionAndCorrelation) {
    const auto regression = atlas::data_analysis::linear_regression({1.0, 2.0, 3.0, 4.0},
                                                                   {5.0, 7.0, 9.0, 11.0});
    EXPECT_NEAR(regression.slope, 2.0, 1e-12);
    EXPECT_NEAR(regression.intercept, 3.0, 1e-12);
    EXPECT_NEAR(regression.correlation, 1.0, 1e-12);
    EXPECT_NEAR(regression.r_squared, 1.0, 1e-12);
    const std::vector<double> missing_x{
        1.0, 2.0, 3.0, std::numeric_limits<double>::quiet_NaN(), 5.0};
    const auto missing_regression = atlas::data_analysis::linear_regression(
        missing_x, {5.0, 7.0, 9.0, 11.0, 13.0});
    EXPECT_NEAR(missing_regression.slope, 2.0, 1e-12);
    EXPECT_NEAR(missing_regression.intercept, 3.0, 1e-12);
    EXPECT_THROW(atlas::data_analysis::linear_regression({1.0}, {2.0}), AtlasError);
    EXPECT_THROW(atlas::data_analysis::linear_regression({1.0, 1.0}, {2.0, 3.0}), AtlasError);
    EXPECT_THROW(atlas::data_analysis::linear_regression({1.0, 2.0}, {1.0}), AtlasError);
    const auto constant_y = atlas::data_analysis::linear_regression({1.0, 2.0, 3.0},
                                                                    {4.0, 4.0, 4.0});
    EXPECT_NEAR(constant_y.slope, 0.0, 1e-12);
    EXPECT_NEAR(constant_y.intercept, 4.0, 1e-12);
    EXPECT_NEAR(constant_y.r_squared, 1.0, 1e-12);

    const auto quadratic = atlas::data_analysis::polynomial_regression(
        {-2.0, -1.0, 0.0, 1.0, 2.0}, {4.0, 1.0, 0.0, 1.0, 4.0}, 2);
    ASSERT_EQ(quadratic.size(), 3U);
    EXPECT_NEAR(quadratic[0], 0.0, 1e-10);
    EXPECT_NEAR(quadratic[1], 0.0, 1e-10);
    EXPECT_NEAR(quadratic[2], 1.0, 1e-10);
    const auto linear_poly = atlas::data_analysis::polynomial_regression(
        {0.0, 1.0, 2.0, 3.0}, {1.0, 3.0, 5.0, 7.0}, 1);
    EXPECT_NEAR(linear_poly[0], 1.0, 1e-10);
    EXPECT_NEAR(linear_poly[1], 2.0, 1e-10);
    EXPECT_THROW(atlas::data_analysis::polynomial_regression({1.0, 2.0}, {1.0, 2.0}, 2),
                 AtlasError);
    EXPECT_THROW(atlas::data_analysis::polynomial_regression({1.0, 2.0}, {1.0, 2.0}, -1),
                 AtlasError);

    EXPECT_NEAR(atlas::data_analysis::pairwise_pearson_correlation({1.0, 2.0, 3.0, 4.0},
                                                                   {2.0, 4.0, 6.0, 8.0}),
                1.0, 1e-12);
    const std::vector<double> pearson_x{1.0, 2.0, 3.0, 4.0};
    const std::vector<double> squares{1.0, 4.0, 9.0, 16.0};
    EXPECT_LT(atlas::data_analysis::pairwise_pearson_correlation(pearson_x, squares), 0.99);
    EXPECT_NEAR(atlas::data_analysis::pairwise_spearman_correlation(pearson_x, squares), 1.0,
                1e-12);
    const std::vector<double> nan_x{1.0, 2.0, std::numeric_limits<double>::quiet_NaN(), 4.0};
    EXPECT_NEAR(atlas::data_analysis::pairwise_pearson_correlation(nan_x, {2.0, 4.0, 6.0, 8.0}),
                1.0, 1e-12);
    EXPECT_TRUE(std::isnan(atlas::data_analysis::pairwise_pearson_correlation({1.0, 1.0},
                                                                              {2.0, 3.0})));
    EXPECT_THROW(atlas::data_analysis::pairwise_pearson_correlation({1.0}, {1.0, 2.0}),
                 AtlasError);

    const auto matrix = atlas::data_analysis::correlation_matrix(
        {pearson_x, squares, {4.0, 3.0, 2.0, 1.0}});
    ASSERT_EQ(matrix.size(), 3U);
    EXPECT_DOUBLE_EQ(matrix[0][0], 1.0);
    EXPECT_NEAR(matrix[0][1], atlas::data_analysis::pairwise_pearson_correlation(pearson_x,
                                                                                  squares),
                1e-12);
    EXPECT_NEAR(matrix[0][2], -1.0, 1e-12);
    EXPECT_NEAR(matrix[1][2], matrix[2][1], 1e-12);
    EXPECT_TRUE(atlas::data_analysis::correlation_matrix({}).empty());
    EXPECT_THROW(atlas::data_analysis::correlation_matrix({{1.0, 2.0}, {1.0}}), AtlasError);
}

TEST(DataAnalysis, PrincipalComponentAnalysis) {
    const std::vector<std::vector<double>> data{{1.0, 2.0},
                                                {2.0, 4.0},
                                                {3.0, 6.0},
                                                {4.0, 8.0}};
    const auto full = atlas::data_analysis::principal_component_analysis(data);
    ASSERT_EQ(full.explained_variance.size(), 2U);
    ASSERT_EQ(full.components.size(), 2U);
    ASSERT_EQ(full.transformed.size(), 4U);
    EXPECT_NEAR(full.explained_variance[0], 25.0 / 3.0, 1e-10);
    EXPECT_NEAR(full.explained_variance[1], 0.0, 1e-10);
    EXPECT_NEAR(full.explained_variance_ratio[0], 1.0, 1e-10);
    EXPECT_NEAR(full.explained_variance_ratio[1], 0.0, 1e-10);
    ASSERT_EQ(full.components[0].size(), 2U);
    EXPECT_NEAR(full.components[0][0], 1.0 / std::sqrt(5.0), 1e-10);
    EXPECT_NEAR(full.components[0][1], 2.0 / std::sqrt(5.0), 1e-10);
    EXPECT_NEAR(full.transformed[0][0], -7.5 / std::sqrt(5.0), 1e-9);
    EXPECT_NEAR(full.transformed[3][0], 7.5 / std::sqrt(5.0), 1e-9);
    EXPECT_NEAR(full.transformed[2][1], 0.0, 1e-10);

    const auto one = atlas::data_analysis::principal_component_analysis(data, 1);
    ASSERT_EQ(one.explained_variance.size(), 1U);
    ASSERT_EQ(one.components.size(), 1U);
    ASSERT_EQ(one.transformed[0].size(), 1U);
    EXPECT_THROW(atlas::data_analysis::principal_component_analysis(data, 3), AtlasError);
    EXPECT_THROW(atlas::data_analysis::principal_component_analysis({{1.0}}), AtlasError);
    EXPECT_THROW(atlas::data_analysis::principal_component_analysis({{1.0, 2.0}, {2.0}}),
                 AtlasError);
    EXPECT_THROW(atlas::data_analysis::principal_component_analysis(
                     {{1.0, std::numeric_limits<double>::quiet_NaN()}, {2.0, 3.0}}),
                 AtlasError);
    EXPECT_THROW(atlas::data_analysis::principal_component_analysis(
                     {{1.0, 2.0}, {2.0, 4.0}, {3.0}}),
                 AtlasError);
}

}  // namespace
