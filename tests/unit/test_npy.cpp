#include <catch2/catch_test_macros.hpp>
#include <fstream>
#include <vector>

#include "common/npy.hpp"
#include "fixtures.hpp"

TEST_CASE(".npy uint32 writer and reader round trip") {
  const std::vector<std::uint32_t> data = {0, 1, 2, 3, 4, 5, 0xffffffffu, 7, 8};
  const std::string path = test_tmp("u.npy");
  blz::write_npy_u32(path, data, 3, 3);
  blz::NpyU32View v(path);
  CHECK(v.rows() == 3);
  CHECK(v.cols() == 3);
  CHECK(std::vector<std::uint32_t>(v.data().begin(), v.data().end()) == data);
  CHECK(v.row(2)[1] == 7);
  blz::write_npy_f64(path, std::vector<double>{1, 2}, 1, 2);
  CHECK_THROWS(blz::NpyU32View(path));  // wrong dtype
}

TEST_CASE(".npy uint8 reader, 1-D and 2-D (blz coverage --pred)") {
  // What numpy.save writes for a 1-D uint8 array.
  auto write = [](const std::string& path, const std::string& shape, const std::vector<std::uint8_t>& data) {
    std::string dict = "{'descr': '|u1', 'fortran_order': False, 'shape': " + shape + ", }";
    dict.append((64 - (10 + dict.size() + 1) % 64) % 64, ' ');
    dict += '\n';
    std::string h = std::string("\x93NUMPY\x01\x00", 8) + char(dict.size() & 0xff) + char(dict.size() >> 8) + dict;
    std::ofstream out(path, std::ios::binary);
    out.write(h.data(), std::streamsize(h.size()));
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
  };
  const std::vector<std::uint8_t> data = {255, 0, 1, 1, 255};
  const std::string path = test_tmp("p.npy");
  write(path, "(5,)", data);
  blz::NpyU8View v(path);
  CHECK(v.rows() == 5);
  CHECK(v.cols() == 1);
  CHECK(std::vector<std::uint8_t>(v.data().begin(), v.data().end()) == data);
  write(path, "(5, 1)", data);
  CHECK(blz::NpyU8View(path).rows() == 5);
  write(path, "(6,)", data);
  CHECK_THROWS(blz::NpyU8View(path));  // data size does not match the shape
  CHECK_THROWS(blz::NpyU32View(path));  // wrong dtype
}
