#include <gtest/gtest.h>

#include <sstream>

#include "atlas/core/error.hpp"
#include "atlas/core/logger.hpp"

using atlas::core::ErrorCode;
using atlas::core::LogLevel;
using atlas::core::Logger;
using atlas::core::parse_log_level;

TEST(Logger, FiltersByLevel) {
    std::ostringstream stream;
    Logger logger(stream, LogLevel::warn);
    logger.trace("trace");
    logger.debug("debug");
    logger.info("info");
    logger.warn("warning");
    logger.error("failure");
    EXPECT_EQ(stream.str(), "[WARN] warning\n[ERROR] failure\n");
}

TEST(Logger, ChangesLevelAndCanBeDisabled) {
    std::ostringstream stream;
    Logger logger(stream, LogLevel::error);
    logger.set_level(LogLevel::debug);
    EXPECT_EQ(logger.level(), LogLevel::debug);
    logger.debug("visible");
    logger.set_level(LogLevel::off);
    logger.error("hidden");
    EXPECT_EQ(stream.str(), "[DEBUG] visible\n");
}

TEST(Logger, ParsesLevelsCaseInsensitively) {
    EXPECT_EQ(parse_log_level("TRACE"), LogLevel::trace);
    EXPECT_EQ(parse_log_level("warning"), LogLevel::warn);
    EXPECT_THROW((void)parse_log_level("verbose"), atlas::core::AtlasError);
    try {
        (void)parse_log_level("verbose");
    } catch (const atlas::core::AtlasError& error) {
        EXPECT_EQ(error.code(), ErrorCode::configuration_error);
    }
}
