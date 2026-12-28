#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

#include "atlas/core/config.hpp"
#include "atlas/core/error.hpp"
#include "atlas/core/logger.hpp"

using atlas::core::AppSettings;
using atlas::core::ErrorCode;
using atlas::core::LogLevel;

namespace {

std::optional<std::string> fake_env(std::string_view name) {
    if (name == "ATLAS_PRECISION") return std::string("5");
    if (name == "ATLAS_TOLERANCE") return std::string("1e-6");
    if (name == "ATLAS_MAX_ITERATIONS") return std::string("250");
    if (name == "ATLAS_NUMBER_FIXED") return std::string("true");
    if (name == "ATLAS_LOG_LEVEL") return std::string("debug");
    if (name == "ATLAS_DATABASE_URL") return std::string("postgresql://localhost/atlas");
    return std::nullopt;
}

std::optional<std::string> invalid_env(std::string_view name) {
    if (name == "ATLAS_PRECISION") return std::string("99");
    return std::nullopt;
}

}  // namespace

TEST(Config, AppliesEnvironmentOverrides) {
    AppSettings settings;
    const auto result = atlas::core::apply_environment(settings, &fake_env);
    EXPECT_EQ(result.precision, 5);
    EXPECT_DOUBLE_EQ(result.tolerance, 1e-6);
    EXPECT_EQ(result.max_iterations, 250);
    EXPECT_TRUE(result.fixed);
    EXPECT_EQ(result.log_level, LogLevel::debug);
    EXPECT_EQ(result.database_url, "postgresql://localhost/atlas");
}

TEST(Config, RejectsInvalidEnvironment) {
    try {
        (void)atlas::core::apply_environment(AppSettings{}, &invalid_env);
        FAIL() << "expected configuration_error";
    } catch (const atlas::core::AtlasError& error) {
        EXPECT_EQ(error.code(), ErrorCode::configuration_error);
    }
}

TEST(Config, ValidatesSettings) {
    AppSettings invalid;
    invalid.precision = 18;
    EXPECT_THROW(atlas::core::validate_settings(invalid), atlas::core::AtlasError);
    invalid = AppSettings{};
    invalid.tolerance = 0.0;
    EXPECT_THROW(atlas::core::validate_settings(invalid), atlas::core::AtlasError);
    invalid = AppSettings{};
    invalid.max_iterations = 0;
    EXPECT_THROW(atlas::core::validate_settings(invalid), atlas::core::AtlasError);
}

TEST(Config, SavesAndLoadsSettings) {
    const auto path = std::filesystem::temp_directory_path() / "atlas_config_test.conf";
    std::filesystem::remove(path);
    AppSettings settings;
    settings.precision = 6;
    settings.tolerance = 1e-12;
    settings.max_iterations = 77;
    settings.fixed = true;
    settings.log_level = LogLevel::info;
    settings.database_url = "postgresql://atlas@localhost/db";
    atlas::core::save_settings(path, settings);

    const auto loaded = atlas::core::load_settings(path);
    EXPECT_EQ(loaded.precision, 6);
    EXPECT_DOUBLE_EQ(loaded.tolerance, 1e-12);
    EXPECT_EQ(loaded.max_iterations, 77);
    EXPECT_TRUE(loaded.fixed);
    EXPECT_EQ(loaded.log_level, LogLevel::info);
    EXPECT_EQ(loaded.database_url, settings.database_url);
    std::filesystem::remove(path);
}

TEST(Config, RejectsMalformedSettingsFile) {
    const auto path = std::filesystem::temp_directory_path() / "atlas_bad_config.conf";
    {
        std::ofstream file(path);
        file << "precision 10\n";
    }
    EXPECT_THROW((void)atlas::core::load_settings(path), atlas::core::AtlasError);
    std::filesystem::remove(path);
}
