#pragma once

#include <mutex>
#include <ostream>
#include <string_view>

namespace atlas::core {

enum class LogLevel { trace = 0, debug = 1, info = 2, warn = 3, error = 4, off = 5 };

std::string_view log_level_name(LogLevel level) noexcept;
LogLevel parse_log_level(std::string_view text);

class Logger {
public:
    Logger(std::ostream& output, LogLevel level = LogLevel::info, bool timestamps = false);

    void set_level(LogLevel level) noexcept;
    LogLevel level() const noexcept;

    void log(LogLevel level, std::string_view message);
    void trace(std::string_view message);
    void debug(std::string_view message);
    void info(std::string_view message);
    void warn(std::string_view message);
    void error(std::string_view message);

private:
    std::ostream& output_;
    mutable std::mutex mutex_;
    LogLevel level_;
    bool timestamps_;
};

}  // namespace atlas::core
