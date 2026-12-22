#pragma once

#include <cstdint>
#include <concepts>

namespace neohnsw {

template <typename T>
concept Int32OrFloat32 = std::same_as<T, std::int32_t> || std::same_as<T, float>; // TODO: check float size

} // namespace neohnsw