#pragma once

#include <neohnsw/io.hpp>

#include <istream>
#include <utility>

namespace neohnsw::detail {

template <Int32OrFloat32 T>
auto read_xvecs(std::istream& input, std::size_t file_size, std::size_t max_rows)
    -> std::expected<VectorDataset<T>, IOError>
{
    std::int32_t raw_dim{};
    if (file_size < sizeof(raw_dim) ||
        !input.read(reinterpret_cast<char*>(&raw_dim), sizeof(raw_dim)) || raw_dim <= 0)
        return std::unexpected(IOError::MalformedFileError);

    const auto dim = static_cast<std::size_t>(raw_dim);
    if (dim > (file_size - sizeof(raw_dim)) / sizeof(T))
        return std::unexpected(IOError::MalformedFileError);

    const auto payload_size = dim * sizeof(T);
    const auto record_size = sizeof(raw_dim) + payload_size;
    if (file_size % record_size != 0 || !std::in_range<std::streamsize>(payload_size))
        return std::unexpected(IOError::MalformedFileError);

    auto count = file_size / record_size;
    if (max_rows != 0 && max_rows < count)
        count = max_rows;

    VectorDataset<T> dataset{.dim = dim, .count = count};
    dataset.data.resize(count * dim);
    for (std::size_t i = 0; i < count; ++i) {
        if (i != 0) {
            std::int32_t row_dim{};
            if (!input.read(reinterpret_cast<char*>(&row_dim), sizeof(row_dim)) || row_dim != raw_dim)
                return std::unexpected(IOError::MalformedFileError);
        }
        if (!input.read(reinterpret_cast<char*>(dataset.data.data() + i * dim),
                        static_cast<std::streamsize>(payload_size)))
            return std::unexpected(IOError::MalformedFileError);
    }
    return dataset;
}

} // namespace neohnsw::detail
