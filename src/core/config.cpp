#include "atlas/core/config.hpp"

#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

#include "atlas/core/error.hpp"
#include "atlas/core/format.hpp"

namespace atlas::core {

namespace {

std::optional<std::string> system_env(std::string_view name) {
    const std::string key(name);
    const char* value = std::getenv(key.c_str());
    if (value == nullptr) {
        return std::nullopt;
    }
    return std::string(value);
}

std::string lower(std::string_view text) {
    std::string result;
    result.reserve(text.size());
    for (char c : text) {
        result.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return result;
}

}  // namespace

void validate_settings(const AppSettings& settings) {
    if (settings.precision < 0 || settings.precision > 17) {
        throw AtlasError(ErrorCode::configuration_error,
                         "precision must be between 0 and 17", "validate_settings");
    }
    if (!std::isfinite(settings.tolerance) || settings.tolerance <= 0.0) {
        throw AtlasError(ErrorCode::configuration_error,
                         "tolerance must be finite and positive", "validate_settings");
    }
    if (settings.max_iterations <= 0) {
        throw AtlasError(ErrorCode::configuration_error,
                         "max_iterations must be positive", "validate_settings");
    }
}

AppSettings apply_environment(const AppSettings& settings, EnvLookup lookup) {
    if (lookup == nullptr) {
        lookup = &system_env;
    }
    AppSettings result = settings;
    if (const auto value = lookup("ATLAS_PRECISION")) {
        auto parsed = parse_integer(*value);
        if (!parsed) {
            throw AtlasError(ErrorCode::configuration_error,
                             "ATLAS_PRECISION: " + parsed.error_message(),
                             "apply_environment");
        }
        if (parsed.value() < 0 || parsed.value() > 17) {
            throw AtlasError(ErrorCode::configuration_error,
                             "ATLAS_PRECISION must be between 0 and 17",
                             "apply_environment");
        }
        result.precision = static_cast<int>(parsed.value());
    }
    if (const auto value = lookup("ATLAS_TOLERANCE")) {
        auto parsed = parse_double(*value);
        if (!parsed) {
            throw AtlasError(ErrorCode::configuration_error,
                             "ATLAS_TOLERANCE: " + parsed.error_message(),
                             "apply_environment");
        }
        result.tolerance = parsed.value();
    }
    if (const auto value = lookup("ATLAS_MAX_ITERATIONS")) {
        auto parsed = parse_integer(*value);
        if (!parsed || parsed.value() <= 0) {
            throw AtlasError(ErrorCode::configuration_error,
                             "ATLAS_MAX_ITERATIONS must be a positive integer",
                             "apply_environment");
        }
        result.max_iterations = static_cast<int>(parsed.value());
    }
    if (const auto value = lookup("ATLAS_NUMBER_FIXED")) {
        const std::string flag = lower(*value);
        if (flag != "true" && flag != "false" && flag != "1" && flag != "0") {
            throw AtlasError(ErrorCode::configuration_error,
                             "ATLAS_NUMBER_FIXED must be true or false",
                             "apply_environment");
        }
        result.fixed = flag == "true" || flag == "1";
    }
    if (const auto value = lookup("ATLAS_LOG_LEVEL")) {
        result.log_level = parse_log_level(*value);
    }
    if (const auto value = lookup("ATLAS_DATABASE_URL")) {
        result.database_url = *value;
    }
    validate_settings(result);
    return result;
}

AppSettings load_settings(const std::filesystem::path& path) {
    AppSettings settings;
    if (!std::filesystem::exists(path)) {
        return settings;
    }
    std::ifstream input(path);
    if (!input) {
        throw AtlasError(ErrorCode::io_error,
                         "cannot open settings file: " + path.string(), "load_settings");
    }
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const std::string cleaned = trim(line);
        if (cleaned.empty() || cleaned.front() == '#') {
            continue;
        }
        const auto separator = cleaned.find('=');
        if (separator == std::string::npos) {
            throw AtlasError(ErrorCode::configuration_error,
                             "expected key=value at line " + std::to_string(line_number),
                             "load_settings");
        }
        const std::string key = trim(cleaned.substr(0, separator));
        const std::string value = trim(cleaned.substr(separator + 1));
        if (key == "precision") {
            auto parsed = parse_integer(value);
            if (!parsed) {
                throw AtlasError(ErrorCode::configuration_error,
                                 "invalid precision at line " + std::to_string(line_number),
                                 "load_settings");
            }
            settings.precision = static_cast<int>(parsed.value());
        } else if (key == "tolerance") {
            auto parsed = parse_double(value);
            if (!parsed) {
                throw AtlasError(ErrorCode::configuration_error,
                                 "invalid tolerance at line " + std::to_string(line_number),
                                 "load_settings");
            }
            settings.tolerance = parsed.value();
        } else if (key == "max_iterations") {
            auto parsed = parse_integer(value);
            if (!parsed) {
                throw AtlasError(ErrorCode::configuration_error,
                                 "invalid max_iterations at line " + std::to_string(line_number),
                                 "load_settings");
            }
            settings.max_iterations = static_cast<int>(parsed.value());
        } else if (key == "fixed") {
            const std::string flag = lower(value);
            if (flag == "true") {
                settings.fixed = true;
            } else if (flag == "false") {
                settings.fixed = false;
            } else {
                throw AtlasError(ErrorCode::configuration_error,
                                 "invalid fixed flag at line " + std::to_string(line_number),
                                 "load_settings");
            }
        } else if (key == "log_level") {
            settings.log_level = parse_log_level(value);
        } else if (key == "database_url") {
            settings.database_url = value;
        } else {
            throw AtlasError(ErrorCode::configuration_error,
                             "unknown setting '" + key + "' at line " +
                                 std::to_string(line_number),
                             "load_settings");
        }
    }
    validate_settings(settings);
    return settings;
}

void save_settings(const std::filesystem::path& path, const AppSettings& settings) {
    validate_settings(settings);
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const std::filesystem::path temporary = path.string() + ".tmp";
    std::ofstream output(temporary, std::ios::trunc);
    if (!output) {
        throw AtlasError(ErrorCode::io_error,
                         "cannot write settings file: " + path.string(), "save_settings");
    }
    output << "# ATLAS settings\n";
    output << "precision=" << settings.precision << '\n';
    output << "tolerance=" << format_number(settings.tolerance, {17, false, false}) << '\n';
    output << "max_iterations=" << settings.max_iterations << '\n';
    output << "fixed=" << (settings.fixed ? "true" : "false") << '\n';
    output << "log_level=" << log_level_name(settings.log_level) << '\n';
    output << "database_url=" << settings.database_url << '\n';
    output.close();
    if (!output) {
        throw AtlasError(ErrorCode::io_error,
                         "failed while writing settings file: " + path.string(),
                         "save_settings");
    }
    std::error_code ec;
    std::filesystem::rename(temporary, path, ec);
    if (ec) {
        throw AtlasError(ErrorCode::io_error,
                         "cannot replace settings file: " + ec.message(), "save_settings");
    }
}

std::filesystem::path default_settings_path() {
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && *xdg != '\0') {
        return std::filesystem::path(xdg) / "atlas" / "settings.conf";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return std::filesystem::path(home) / ".config" / "atlas" / "settings.conf";
    }
    return std::filesystem::path(".atlas") / "settings.conf";
}

}  // namespace atlas::core
