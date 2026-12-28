#include <gtest/gtest.h>

#include "atlas/core/version.hpp"

TEST(Version, ReportsProjectIdentity) {
    EXPECT_EQ(atlas::core::kProjectName, "ATLAS");
    EXPECT_FALSE(atlas::core::version_string().empty());
    EXPECT_FALSE(atlas::core::build_compiler().empty());
}
