#pragma once

#include <string>
#include <string_view>

#include "atlas/core/error.hpp"

namespace atlas::core {

struct NumberFormat {
    int precision{10};
    bool fixed{false};
    bool scientific{false};
};

std::string format_number(double value, const NumberFormat& format = {});
std::string format_integer(long long value);
std::string trim(std::string_view text);
Result<double> parse_double(std::string_view text);
Result<long long> parse_integer(std::string_view text);

}  // namespace atlas::core
