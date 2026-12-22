#include <gtest/gtest.h>
#include <neohnsw/io.hpp>

#include "xvecs_reader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace neohnsw {
namespace {

class XvecsIOTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        temp_dir_ = std::filesystem::temp_directory_path() /
                    ("neohnsw_io_" + std::string(info->name()));
        std::filesystem::create_directories(temp_dir_);
    }

    void TearDown() override {
        std::filesystem::remove_all(temp_dir_);
    }

    template <Int32OrFloat32 T>
    std::filesystem::path write_xvecs(const std::string& filename,
                                      std::int32_t dim,
                                      const std::vector<T>& flat_data) {
        auto path = temp_dir_ / filename;
        std::ofstream out(path, std::ios::binary);
        const std::size_t count = flat_data.size() / static_cast<std::size_t>(dim);
        for (std::size_t i = 0; i < count; ++i) {
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
            out.write(reinterpret_cast<const char*>(flat_data.data() + i * static_cast<std::size_t>(dim)),
                      static_cast<std::streamsize>(static_cast<std::size_t>(dim) * sizeof(T)));
        }
        return path;
    }

    std::filesystem::path write_raw(const std::string& filename,
                                    std::span<const std::uint8_t> bytes) {
        auto path = temp_dir_ / filename;
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        return path;
    }

    std::filesystem::path temp_dir_;
};

TEST_F(XvecsIOTest, LoadsValidFvecs) {
    const std::vector<float> expected = {
        1.0f,  2.5f, -3.0f,
        4.25f, 0.0f,  9.5f,
        std::numeric_limits<float>::min(), 0.0f, std::numeric_limits<float>::max(),
    };
    const auto path = write_xvecs<float>("valid.fvecs", 3, expected);

    const auto result = load_xvecs<float>(path.string());

    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->dim, std::size_t{3});
    EXPECT_EQ(result->count, std::size_t{3});
    EXPECT_EQ(result->data, expected);
}

TEST_F(XvecsIOTest, MissingFileReturnsFileOpenError) {
    const auto missing = temp_dir_ / "does_not_exist.fvecs";

    const auto result = load_xvecs<float>(missing.string());

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), IOError::FileOpenError);
}


TEST_F(XvecsIOTest, LoadsValidIvecs) {
    const std::vector<std::int32_t> expected = { 
        2, 3, 3, 2,
        std::numeric_limits<std::int32_t>::min(), 8, 9 , std::numeric_limits<std::int32_t>::max(),
        -5, 49, 0, 12,
    };

    const auto path = write_xvecs<std::int32_t>("valid.ivecs", 4, expected);

    const auto result = load_xvecs<std::int32_t>(path.string());

    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->dim, std::size_t{4});
    EXPECT_EQ(result->count, std::size_t{3});
    EXPECT_EQ(result->data, expected);
}

TEST_F(XvecsIOTest, MaxRowsLimitsLoadedRecords) {
    const std::vector<float> expected = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
        7.0f, 8.0f,
        9.0f, 10.0f,
    };
    const auto path = write_xvecs<float>("five_rows.fvecs", 2, expected);

    const auto limited = load_xvecs<float>(path.string(), 2);
    ASSERT_TRUE(limited.has_value());
    EXPECT_EQ(limited->dim, std::size_t{2});
    EXPECT_EQ(limited->count, std::size_t{2});
    EXPECT_EQ(limited->data, (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}));

    const auto all = load_xvecs<float>(path.string(), 100);
    ASSERT_TRUE(all.has_value());
    EXPECT_EQ(all->dim, std::size_t{2});
    EXPECT_EQ(all->count, std::size_t{5});
    EXPECT_EQ(all->data, expected);
}

TEST_F(XvecsIOTest, EmptyOrTinyFileReturnsMalformedError) {
    const auto empty_file = write_raw("empty.fvecs", {});
    const auto empty_result = load_xvecs<float>(empty_file.string());

    ASSERT_FALSE(empty_result.has_value());
    EXPECT_EQ(empty_result.error(), IOError::MalformedFileError);

    const auto small_file = write_raw("small.fvecs", std::to_array<std::uint8_t>({0x01, 0x01}));
    const auto small_result = load_xvecs<float>(small_file.string());

    ASSERT_FALSE(small_result.has_value());
    EXPECT_EQ(small_result.error(), IOError::MalformedFileError);
}

TEST_F(XvecsIOTest, TruncatedVectorReturnsMalformedError) {
    const auto path = write_xvecs<float>("truncated.fvecs", 4, {1.0f, 2.0f, 3.0f, 4.0f});
    std::filesystem::resize_file(path, sizeof(std::int32_t) + 2 * sizeof(float));

    const auto result = load_xvecs<float>(path.string());

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), IOError::MalformedFileError);
}

TEST_F(XvecsIOTest, RejectsShortReadsAfterSizeCheck) {
    constexpr std::array<std::int32_t, 6> rows{2, 10, 20, 2, 30, 40};
    const std::string bytes{reinterpret_cast<const char*>(rows.data()), sizeof(rows)};
    for (std::size_t available = 0; available < bytes.size(); ++available) {
        SCOPED_TRACE(available);
        std::istringstream input{bytes.substr(0, available)};
        const auto result = detail::read_xvecs<std::int32_t>(input, bytes.size(), 0);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), IOError::MalformedFileError);
    }
}

TEST_F(XvecsIOTest, InconsistentRowDimReturnsMalformedError) {
    const auto path = write_xvecs<float>("inconsistent.fvecs", 3, {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
    });
    constexpr auto second_header = static_cast<std::streamoff>(sizeof(std::int32_t) + 3 * sizeof(float));
    const std::int32_t wrong_dim = 99;
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    // Overwrite the second header so the file still passes the size check.
    file.seekp(second_header);
    file.write(reinterpret_cast<const char*>(&wrong_dim), sizeof(wrong_dim));
    file.close();
    ASSERT_TRUE(file);

    const auto first_row = load_xvecs<float>(path.string(), 1);
    ASSERT_TRUE(first_row.has_value());

    const auto result = load_xvecs<float>(path.string());
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), IOError::MalformedFileError);
}

} // namespace
} // namespace neohnsw
