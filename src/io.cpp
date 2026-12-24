#include <neohnsw/io.hpp>

#include <algorithm>
#include <fstream>
#include <istream>
#include <stdfloat>
#include <string>
#include <utility>

namespace neohnsw {
namespace {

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

    const auto rows = file_size / record_size;
    const auto count = max_rows == 0 ? rows : std::min(rows, max_rows);

    VectorDataset<T> dataset{dim, count, std::vector<T>(count * dim)};

    for (std::size_t i = 0; i < count; ++i) {
        if (i != 0) {
            std::int32_t row_dim{};
            if (!input.read(reinterpret_cast<char*>(&row_dim), sizeof(row_dim)) || row_dim != raw_dim)
                return std::unexpected(IOError::MalformedFileError);
        }

        auto* row = reinterpret_cast<char*>(dataset.row(i).data());
        if (!input.read(row, static_cast<std::streamsize>(payload_size)))
            return std::unexpected(IOError::MalformedFileError);
    }

    return dataset;
}

} // namespace

template <Int32OrFloat32 T>
auto load_xvecs(std::string_view path, std::size_t max_rows) -> std::expected<VectorDataset<T>, IOError>
{
    std::ifstream file{std::string{path}, std::ios::binary | std::ios::ate};
    if (!file)
        return std::unexpected(IOError::FileOpenError);

    const std::streamoff file_size = file.tellg();
    if (!std::in_range<std::size_t>(file_size) || !file.seekg(0, std::ios::beg))
        return std::unexpected(IOError::MalformedFileError);

    return read_xvecs<T>(file, static_cast<std::size_t>(file_size), max_rows);
}

template auto load_xvecs<std::float32_t>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<std::float32_t>, IOError>;

template auto load_xvecs<std::int32_t>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<std::int32_t>, IOError>;

} // namespace neohnsw
