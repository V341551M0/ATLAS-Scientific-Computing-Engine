#include "atlas/core/logger.hpp"

#include <chrono>
#include <cctype>
#include <ctime>
#include <iomanip>
#include <string>
#include <thread>

#include "atlas/core/error.hpp"

namespace atlas::core {

std::string_view log_level_name(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::trace: return "TRACE";
        case LogLevel::debug: return "DEBUG";
        case LogLevel::info: return "INFO";
        case LogLevel::warn: return "WARN";
        case LogLevel::error: return "ERROR";
        case LogLevel::off: return "OFF";
    }
    return "UNKNOWN";
}

LogLevel parse_log_level(std::string_view text) {
    std::string lowered;
    lowered.reserve(text.size());
    for (char c : text) {
        lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lowered == "trace") return LogLevel::trace;
    if (lowered == "debug") return LogLevel::debug;
    if (lowered == "info") return LogLevel::info;
    if (lowered == "warn" || lowered == "warning") return LogLevel::warn;
    if (lowered == "error") return LogLevel::error;
    if (lowered == "off") return LogLevel::off;
    throw AtlasError(ErrorCode::configuration_error,
                     "unknown log level: " + std::string(text), "parse_log_level");
}

Logger::Logger(std::ostream& output, LogLevel level, bool timestamps)
    : output_(output), level_(level), timestamps_(timestamps) {}

void Logger::set_level(LogLevel level) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    level_ = level;
}

LogLevel Logger::level() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return level_;
}

void Logger::log(LogLevel level, std::string_view message) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (level_ == LogLevel::off || level < level_) {
        return;
    }
    if (timestamps_) {
        const auto now = std::chrono::system_clock::now();
        const std::time_t time = std::chrono::system_clock::to_time_t(now);
        std::tm utc{};
        gmtime_r(&time, &utc);
        output_ << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ") << ' ';
    }
    output_ << '[' << log_level_name(level) << "] " << message << '\n';
}

void Logger::trace(std::string_view message) { log(LogLevel::trace, message); }
void Logger::debug(std::string_view message) { log(LogLevel::debug, message); }
void Logger::info(std::string_view message) { log(LogLevel::info, message); }
void Logger::warn(std::string_view message) { log(LogLevel::warn, message); }
void Logger::error(std::string_view message) { log(LogLevel::error, message); }

}  // namespace atlas::core
