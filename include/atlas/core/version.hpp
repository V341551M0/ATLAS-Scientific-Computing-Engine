#pragma once

#include <string_view>

namespace atlas::core {

inline constexpr std::string_view kProjectName = "ATLAS";
inline constexpr std::string_view kProjectVersion = ATLAS_VERSION;
inline constexpr std::string_view kProjectTagline = "Engineering Mathematics into Computation";

std::string_view version_string() noexcept;
std::string_view build_compiler() noexcept;
std::string_view build_type() noexcept;

}  // namespace atlas::core
