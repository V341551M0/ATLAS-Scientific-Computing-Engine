#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "atlas/core/error.hpp"

using atlas::core::AtlasError;
using atlas::core::ErrorCode;
using atlas::core::Result;

TEST(Error, FormatsCodeAndContext) {
    const AtlasError error(ErrorCode::singular_matrix, "matrix is singular", "LU");
    EXPECT_EQ(error.code(), ErrorCode::singular_matrix);
    EXPECT_EQ(error.message(), "matrix is singular");
    EXPECT_EQ(error.context(), "LU");
    EXPECT_STREQ(error.what(), "[singular_matrix] LU: matrix is singular");
    EXPECT_EQ(std::string(atlas::core::error_code_name(ErrorCode::parse_error)), "parse_error");
}

TEST(Result, CarriesValue) {
    auto result = Result<int>::ok(42);
    ASSERT_TRUE(result.has_value());
    EXPECT_TRUE(static_cast<bool>(result));
    EXPECT_EQ(result.value(), 42);
    EXPECT_EQ(result.value_or(0), 42);
    EXPECT_THROW((void)result.error(), AtlasError);
}

TEST(Result, CarriesErrorAndThrowsOnValueAccess) {
    auto result = Result<int>::failure(ErrorCode::parse_error, "not a number");
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error_code(), ErrorCode::parse_error);
    EXPECT_EQ(result.error_message(), "not a number");
    EXPECT_EQ(result.error().code, ErrorCode::parse_error);
    EXPECT_EQ(result.value_or(7), 7);
    try {
        (void)result.value();
        FAIL() << "expected AtlasError";
    } catch (const AtlasError& error) {
        EXPECT_EQ(error.code(), ErrorCode::parse_error);
        EXPECT_EQ(error.context(), "Result::value");
    }
}

TEST(Result, SupportsMoveOnlyTypes) {
    auto result = Result<std::unique_ptr<int>>::ok(std::make_unique<int>(9));
    ASSERT_TRUE(result.has_value());
    auto ptr = std::move(result).value();
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(*ptr, 9);
}
