#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atlas/core/error.hpp"
#include "atlas/core/format.hpp"

using atlas::core::ErrorCode;
using atlas::core::NumberFormat;
using atlas::core::format_integer;
using atlas::core::format_number;
using atlas::core::parse_double;
using atlas::core::parse_integer;
using atlas::core::trim;

TEST(Format, FormatsNumbersWithConfiguredPrecision) {
    EXPECT_EQ(format_number(3.141592653589793, {4, true, false}), "3.1416");
    EXPECT_EQ(format_number(1234.5, {2, false, true}), "1.23e+03");
    EXPECT_EQ(format_number(2.0, {0, true, false}), "2");
    EXPECT_EQ(format_number(-0.0, {3, true, false}), "0.000");
    EXPECT_EQ(format_integer(-17), "-17");
}

TEST(Format, HandlesSpecialFloatingPointValues) {
    EXPECT_EQ(format_number(std::numeric_limits<double>::quiet_NaN()), "nan");
    EXPECT_EQ(format_number(std::numeric_limits<double>::infinity()), "inf");
    EXPECT_EQ(format_number(-std::numeric_limits<double>::infinity()), "-inf");
}

TEST(Format, RejectsInvalidPrecision) {
    EXPECT_THROW((void)format_number(1.0, {-1, false, false}), atlas::core::AtlasError);
    EXPECT_THROW((void)format_number(1.0, {18, false, false}), atlas::core::AtlasError);
}

TEST(Format, TrimsWhitespace) {
    EXPECT_EQ(trim(" \t atlas \n"), "atlas");
    EXPECT_EQ(trim("   "), "");
}

TEST(Format, ParsesValidNumbers) {
    auto d = parse_double("  -12.5e-1 ");
    ASSERT_TRUE(d.has_value());
    EXPECT_DOUBLE_EQ(d.value(), -1.25);

    auto i = parse_integer(" +42 ");
    ASSERT_TRUE(i.has_value());
    EXPECT_EQ(i.value(), 42);
}

TEST(Format, RejectsMalformedNumbers) {
    EXPECT_FALSE(parse_double("").has_value());
    EXPECT_FALSE(parse_double("1.2x").has_value());
    EXPECT_EQ(parse_double("1.2x").error_code(), ErrorCode::parse_error);
    EXPECT_FALSE(parse_integer("3.5").has_value());
    EXPECT_EQ(parse_integer("999999999999999999999999").error_code(), ErrorCode::out_of_range);
}
