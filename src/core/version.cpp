#include "atlas/core/version.hpp"

namespace atlas::core {

std::string_view version_string() noexcept { return kProjectVersion; }

std::string_view build_compiler() noexcept {
#if defined(__clang__)
    return "Clang " __clang_version__;
#elif defined(__GNUC__)
    return "GCC " __VERSION__;
#elif defined(_MSC_VER)
    return "MSVC";
#else
    return "unknown";
#endif
}

std::string_view build_type() noexcept {
#if defined(NDEBUG)
    return "Release";
#else
    return "Debug";
#endif
}

}  // namespace atlas::core
