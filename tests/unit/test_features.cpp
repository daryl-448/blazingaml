#include <catch2/catch_test_macros.hpp>
#include <vector>

#include "runtime/features.hpp"

using namespace blz;

TEST_CASE("bin_index: bin edges, open last bin, drops below b_0 and below 2") {
  const std::vector<std::uint32_t> bins = {2, 3, 5, 8};
  CHECK(bin_index(bins, 0) == -1);
  CHECK(bin_index(bins, 1) == -1);
  CHECK(bin_index(bins, 2) == 0);
  CHECK(bin_index(bins, 3) == 1);
  CHECK(bin_index(bins, 4) == 1);
  CHECK(bin_index(bins, 5) == 2);
  CHECK(bin_index(bins, 7) == 2);
  CHECK(bin_index(bins, 8) == 3);
  CHECK(bin_index(bins, 1000000) == 3);
  const std::vector<std::uint32_t> from1 = {1, 2, 3};  // min size 2 even when bin 1 exists
  CHECK(bin_index(from1, 1) == -1);
  CHECK(bin_index(from1, 2) == 1);
  const std::vector<std::uint32_t> from4 = {4, 6};
  CHECK(bin_index(from4, 3) == -1);
  CHECK(bin_index(from4, 4) == 0);
}

TEST_CASE("add_saturating") {
  std::uint32_t c = UINT32_MAX - 1;
  CHECK_FALSE(add_saturating(c));
  CHECK(c == UINT32_MAX);
  CHECK(add_saturating(c));
  CHECK(c == UINT32_MAX);
}

TEST_CASE("column names") {
  const std::vector<std::uint32_t> bins = {2, 3, 5};
  CHECK(column_names(Block::sg, bins) ==
        std::vector<std::string>{"sg[2,3)", "sg[3,5)", "sg[5,inf)"});
}
