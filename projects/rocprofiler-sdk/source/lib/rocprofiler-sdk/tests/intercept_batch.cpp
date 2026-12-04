// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "lib/rocprofiler-sdk/hsa/intercept_batch.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <vector>

namespace rocprofiler
{
namespace hsa
{
namespace
{
struct fake_packet
{
    uint64_t id = 0;
};

// a ring whose slot i holds packet id i
std::vector<fake_packet>
make_ring(uint64_t size)
{
    auto ring = std::vector<fake_packet>(size);
    for(uint64_t i = 0; i < size; ++i)
        ring[i].id = i;
    return ring;
}

std::vector<uint64_t>
ids(const fake_packet* packets, uint64_t count)
{
    auto out = std::vector<uint64_t>{};
    for(uint64_t i = 0; i < count; ++i)
        out.emplace_back(packets[i].id);
    return out;
}

// What ROCr before #2185 does: a batch that wraps the ring is passed as its first ring slot with
// the full count. The copy must hold the batch in ring order, not the memory past the ring's end.
TEST(intercept_batch, wrapped_batch_is_copied_in_ring_order)
{
    const auto ring    = make_ring(8);
    const auto index   = uint64_t{3 * 8 + 6};  // unmasked write index: slot 6, fourth lap
    auto       storage = std::vector<fake_packet>{};

    const auto* out =
        contiguous_intercept_batch(&ring[6], 4, index, ring.data(), ring.size(), storage);

    EXPECT_EQ(out, storage.data());
    EXPECT_EQ(ids(out, 4), (std::vector<uint64_t>{6, 7, 0, 1}));
}

// The failing case seen on MI355X with ROCm 7.2.0: 128 packets, 3 of them before the ring's end.
TEST(intercept_batch, large_wrapped_batch)
{
    const auto ring    = make_ring(256);
    auto       storage = std::vector<fake_packet>{};

    const auto* out =
        contiguous_intercept_batch(&ring[253], 128, 253, ring.data(), ring.size(), storage);

    auto expected = std::vector<uint64_t>{253, 254, 255};
    for(uint64_t i = 0; i < 125; ++i)
        expected.emplace_back(i);
    EXPECT_EQ(ids(out, 128), expected);
}

TEST(intercept_batch, contiguous_batch_is_passed_through)
{
    const auto ring    = make_ring(8);
    auto       storage = std::vector<fake_packet>{};

    // ends before the ring's end, and exactly at it
    EXPECT_EQ(contiguous_intercept_batch(&ring[2], 4, 2, ring.data(), ring.size(), storage),
              &ring[2]);
    EXPECT_EQ(contiguous_intercept_batch(&ring[4], 4, 12, ring.data(), ring.size(), storage),
              &ring[4]);
    EXPECT_TRUE(storage.empty());
}

// A runtime with #2185 passes a wrapped batch in its own staging buffer, already contiguous.
TEST(intercept_batch, staging_buffer_is_passed_through)
{
    const auto ring    = make_ring(8);
    const auto staging = std::vector<fake_packet>{{6}, {7}, {0}, {1}};
    auto       storage = std::vector<fake_packet>{};

    EXPECT_EQ(contiguous_intercept_batch(staging.data(), 4, 6, ring.data(), ring.size(), storage),
              staging.data());
    EXPECT_TRUE(storage.empty());
}

TEST(intercept_batch, unknown_ring_is_passed_through)
{
    const auto packets = std::vector<fake_packet>{{1}, {2}};
    auto       storage = std::vector<fake_packet>{};

    EXPECT_EQ(contiguous_intercept_batch<fake_packet>(packets.data(), 2, 7, nullptr, 8, storage),
              packets.data());
    EXPECT_EQ(contiguous_intercept_batch(packets.data(), 2, 7, packets.data(), 0, storage),
              packets.data());
    EXPECT_TRUE(storage.empty());
}
}  // namespace
}  // namespace hsa
}  // namespace rocprofiler
