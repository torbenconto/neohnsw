#include <neohnsw/io.hpp>

#include <ios>
#include <fstream>

namespace neohnsw {

template <Int32OrFloat32 T>
auto load_xvecs(const std::string_view path, std::size_t max_rows) -> std::expected<VectorDataset<T>, IOError> 
{
    std::ifstream file{std::string{path}, std::ios::binary | std::ios::ate};
    if (!file)
    {
        return std::unexpected(IOError::FileOpenError);
    }

    const std::streamsize file_size{file.tellg()};
    if (file_size < 4)
        return std::unexpected(IOError::MalformedFileError); // too small for header

    file.seekg(0, std::ios::beg);

    std::int32_t raw_dim{0};
    file.read(reinterpret_cast<char*>(&raw_dim), sizeof(raw_dim));

    if (raw_dim <= 0)
        return std::unexpected(IOError::MalformedFileError); // TODO: more descriptive error

    std::size_t dim{static_cast<std::size_t>(raw_dim)};
    const std::size_t record_size{sizeof(std::int32_t) + dim * sizeof(T)};
    if (static_cast<std::size_t>(file_size) % record_size != 0)
        return std::unexpected(IOError::MalformedFileError); // misaligned or truncated
    
    std::size_t record_count{static_cast<std::size_t>(file_size) / record_size};
    if (max_rows > 0 && max_rows < record_count)
        record_count = max_rows;

    VectorDataset<T> dataset{
        .dim = dim,
        .count = record_count,
    };

    dataset.data.resize(record_count * dim);
    file.seekg(0, std::ios::beg);

    for (std::size_t i{0}; i < record_count; ++i) {
        std::int32_t row_dim{0};
        file.read(reinterpret_cast<char *>(&row_dim), sizeof(row_dim));

        if (static_cast<std::size_t>(row_dim) != dim)
            return std::unexpected(IOError::MalformedFileError);

        file.read(reinterpret_cast<char*>(dataset.data.data() + i * dim),
                  static_cast<std::streamsize>(dim * sizeof(T)));
    }

    return dataset;
}

template auto load_xvecs<float>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<float>, IOError>;
template auto load_xvecs<std::int32_t>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<std::int32_t>, IOError>;

} // namespace neohnsw
