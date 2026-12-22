#include <neohnsw/io.hpp>

#include "xvecs_reader.hpp"

#include <fstream>
#include <string>
#include <utility>

namespace neohnsw {

template <Int32OrFloat32 T>
auto load_xvecs(std::string_view path, std::size_t max_rows) -> std::expected<VectorDataset<T>, IOError>
{
    std::ifstream file{std::string{path}, std::ios::binary | std::ios::ate};
    if (!file)
        return std::unexpected(IOError::FileOpenError);

    const std::streamoff file_size = file.tellg();
    if (!std::in_range<std::size_t>(file_size) || !file.seekg(0, std::ios::beg))
        return std::unexpected(IOError::MalformedFileError);

    return detail::read_xvecs<T>(file, static_cast<std::size_t>(file_size), max_rows);
}

template auto load_xvecs<float>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<float>, IOError>;
template auto load_xvecs<std::int32_t>(std::string_view, std::size_t)
    -> std::expected<VectorDataset<std::int32_t>, IOError>;

} // namespace neohnsw
