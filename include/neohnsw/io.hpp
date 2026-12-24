#pragma once

#include <neohnsw/types.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <stdfloat>
#include <string_view>
#include <vector>

namespace neohnsw {

enum class IOError {
    FileOpenError,
    MalformedFileError,
};

template <Int32OrFloat32 T>
struct VectorDataset {
    std::size_t dim = 0;
    std::size_t count = 0;
    std::vector<T> data;

    [[nodiscard]] auto row(std::size_t i) const -> std::span<const T>
    {
        return std::span{data}.subspan(i * dim, dim);
    }

    [[nodiscard]] auto row(std::size_t i) -> std::span<T>
    {
        return std::span{data}.subspan(i * dim, dim);
    }
};

template <Int32OrFloat32 T>
[[nodiscard]] auto load_xvecs(std::string_view path, std::size_t max_rows = 0)
    -> std::expected<VectorDataset<T>, IOError>;

extern template auto load_xvecs<std::float32_t>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<std::float32_t>, IOError>;
extern template auto load_xvecs<std::int32_t>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<std::int32_t>, IOError>;

} // namespace neohnsw
