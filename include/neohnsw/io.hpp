#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>
#include <expected>

#include <neohnsw/types.hpp>

namespace neohnsw {

enum class IOError
{
    FileOpenError,
    MalformedFileError,
};

template <Int32OrFloat32 T>
struct VectorDataset 
{
    std::size_t dim = 0;
    std::size_t count = 0;
    std::vector<T> data; // Flat: vector i, element j is at data[i * dim + j]
};

// Factory for a VectorDataset
template <Int32OrFloat32 T>
[[nodiscard]] auto load_xvecs(const std::string_view path, std::size_t max_rows = 0) -> std::expected<VectorDataset<T>, IOError>;

extern template auto load_xvecs<float>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<float>, IOError>;
extern template auto load_xvecs<std::int32_t>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<std::int32_t>, IOError>;

} // namespace neohnsw
