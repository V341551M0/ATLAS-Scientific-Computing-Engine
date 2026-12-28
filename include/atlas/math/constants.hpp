#pragma once

#include <limits>
#include <numbers>

namespace atlas::math {

template <typename T>
inline constexpr T pi = std::numbers::pi_v<T>;

template <typename T>
inline constexpr T e = std::numbers::e_v<T>;

template <typename T>
inline constexpr T sqrt2 = std::numbers::sqrt2_v<T>;

template <typename T>
inline constexpr T sqrt3 = std::numbers::sqrt3_v<T>;

template <typename T>
inline constexpr T ln2 = std::numbers::ln2_v<T>;

template <typename T>
inline constexpr T ln10 = std::numbers::ln10_v<T>;

template <typename T>
inline constexpr T phi = static_cast<T>(1.61803398874989484820458683436563811772L);

template <typename T>
inline constexpr T euler_mascheroni = static_cast<T>(0.57721566490153286060651209008240243104L);

template <typename T>
inline constexpr T epsilon = std::numeric_limits<T>::epsilon();

}  // namespace atlas::math
