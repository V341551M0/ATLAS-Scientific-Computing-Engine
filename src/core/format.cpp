#include "atlas/core/format.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <system_error>

namespace atlas::core {

namespace {
bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}
}  // namespace

std::string format_number(double value, const NumberFormat& format) {
    if (format.precision < 0 || format.precision > 17) {
        throw AtlasError(ErrorCode::invalid_argument,
                         "precision must be between 0 and 17", "format_number");
    }
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value < 0 ? "-inf" : "inf";
    }
    if (value == 0.0) {
        value = 0.0;
    }
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(format.precision);
    if (format.scientific) {
        stream << std::scientific;
    } else if (format.fixed) {
        stream << std::fixed;
    }
    stream << value;
    return stream.str();
}

std::string format_integer(long long value) { return std::to_string(value); }

std::string trim(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && is_space(text[begin])) {
        ++begin;
    }
    std::size_t end = text.size();
    while (end > begin && is_space(text[end - 1])) {
        --end;
    }
    return std::string(text.substr(begin, end - begin));
}

Result<double> parse_double(std::string_view text) {
    const std::string cleaned = trim(text);
    if (cleaned.empty()) {
        return Result<double>::failure(ErrorCode::parse_error, "empty numeric input");
    }
    double value = 0.0;
    std::string_view view(cleaned);
    if (view.front() == '+') {
        view.remove_prefix(1);
    }
    if (view.empty()) {
        return Result<double>::failure(ErrorCode::parse_error,
                                       "invalid floating-point value: " + cleaned);
    }
    const char* first = view.data();
    const char* last = first + view.size();
    const auto [pointer, ec] = std::from_chars(first, last, value);
    if (ec == std::errc::result_out_of_range) {
        return Result<double>::failure(ErrorCode::out_of_range,
                                       "numeric value out of range: " + cleaned);
    }
    if (ec != std::errc{} || pointer != last) {
        return Result<double>::failure(ErrorCode::parse_error,
                                       "invalid floating-point value: " + cleaned);
    }
    return Result<double>::ok(value);
}

Result<long long> parse_integer(std::string_view text) {
    const std::string cleaned = trim(text);
    if (cleaned.empty()) {
        return Result<long long>::failure(ErrorCode::parse_error, "empty integer input");
    }
    long long value = 0;
    std::string_view view(cleaned);
    if (view.front() == '+') {
        view.remove_prefix(1);
    }
    if (view.empty()) {
        return Result<long long>::failure(ErrorCode::parse_error,
                                          "invalid integer value: " + cleaned);
    }
    const char* first = view.data();
    const char* last = first + view.size();
    const auto [pointer, ec] = std::from_chars(first, last, value, 10);
    if (ec == std::errc::result_out_of_range) {
        return Result<long long>::failure(ErrorCode::out_of_range,
                                          "integer value out of range: " + cleaned);
    }
    if (ec != std::errc{} || pointer != last) {
        return Result<long long>::failure(ErrorCode::parse_error,
                                          "invalid integer value: " + cleaned);
    }
    return Result<long long>::ok(value);
}

}  // namespace atlas::core
