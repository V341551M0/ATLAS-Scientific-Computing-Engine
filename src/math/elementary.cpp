#include "atlas/math/elementary.hpp"

#include <limits>
#include <numeric>

namespace atlas::math {

namespace {

constexpr std::uint64_t kMaximumFactorialInput = 20;

void require_valid_nk(unsigned int n, unsigned int k, const char* context) {
    if (k > n) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "k must not exceed n", context);
    }
}

}  // namespace

std::uint64_t factorial(unsigned int n) {
    if (n > kMaximumFactorialInput) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "factorial exceeds 64-bit range for n > 20", "factorial");
    }
    std::uint64_t result = 1;
    for (unsigned int i = 2; i <= n; ++i) {
        result *= i;
    }
    return result;
}

std::uint64_t permutations(unsigned int n, unsigned int k) {
    require_valid_nk(n, k, "permutations");
    std::uint64_t result = 1;
    for (unsigned int i = 0; i < k; ++i) {
        const std::uint64_t factor = n - i;
        if (result > std::numeric_limits<std::uint64_t>::max() / factor) {
            throw core::AtlasError(core::ErrorCode::out_of_range,
                                   "permutation count exceeds 64-bit range",
                                   "permutations");
        }
        result *= factor;
    }
    return result;
}

std::uint64_t combinations(unsigned int n, unsigned int k) {
    require_valid_nk(n, k, "combinations");
    if (k > n - k) {
        k = n - k;
    }
    std::uint64_t result = 1;
    const std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
    for (unsigned int i = 1; i <= k; ++i) {
        std::uint64_t numerator = n - k + i;
        std::uint64_t denominator = i;
        std::uint64_t divisor = std::gcd(numerator, denominator);
        numerator /= divisor;
        denominator /= divisor;
        divisor = std::gcd(result, denominator);
        result /= divisor;
        denominator /= divisor;
        if (numerator != 0 && result > maximum / numerator) {
            throw core::AtlasError(core::ErrorCode::out_of_range,
                                   "combination count exceeds 64-bit range",
                                   "combinations");
        }
        result *= numerator;
        if (denominator != 1) {
            throw core::AtlasError(core::ErrorCode::internal_error,
                                   "non-integral binomial recurrence",
                                   "combinations");
        }
    }
    return result;
}

long double falling_factorial(unsigned int n, unsigned int k) {
    require_valid_nk(n, k, "falling_factorial");
    long double result = 1.0L;
    for (unsigned int i = 0; i < k; ++i) {
        result *= static_cast<long double>(n - i);
    }
    return result;
}

}  // namespace atlas::math
