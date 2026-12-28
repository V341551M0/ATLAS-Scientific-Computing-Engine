#pragma once

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "atlas/core/logger.hpp"

namespace atlas::core {

struct AppSettings {
    int precision{10};
    double tolerance{1e-9};
    int max_iterations{1000};
    bool fixed{false};
    LogLevel log_level{LogLevel::warn};
    std::string database_url;
};

using EnvLookup = std::optional<std::string> (*)(std::string_view);

void validate_settings(const AppSettings& settings);
AppSettings apply_environment(const AppSettings& settings, EnvLookup lookup = nullptr);
AppSettings load_settings(const std::filesystem::path& path);
void save_settings(const std::filesystem::path& path, const AppSettings& settings);
std::filesystem::path default_settings_path();

}  // namespace atlas::core
