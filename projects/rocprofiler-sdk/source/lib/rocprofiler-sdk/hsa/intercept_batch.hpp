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
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once

#include <cstdint>
#include <vector>

namespace rocprofiler
{
namespace hsa
{
/// The packets of an intercepted batch as one contiguous array.
///
/// ROCr before 9baa65a8b7 (#2185) passes a queue interceptor a batch that wraps around the end of
/// the intercept queue's ring as `&ring[index & (ring_size - 1)]` with the full count, so the
/// batch's tail lies past the end of the ring. When `packets` is that ring slot and the batch runs
/// past the end, the packets are copied in ring order into `storage` and `storage.data()` is
/// returned. Otherwise `packets` is returned unchanged: later runtimes pass a wrapped batch in
/// their own staging buffer, which is never a ring slot.
///
/// `ring_size` is the ring's packet count, a power of two.
template <typename PacketT>
const PacketT*
contiguous_intercept_batch(const PacketT*        packets,
                           uint64_t              count,
                           uint64_t              index,
                           const PacketT*        ring,
                           uint64_t              ring_size,
                           std::vector<PacketT>& storage)
{
    if(ring == nullptr || ring_size == 0 || count > ring_size) return packets;

    const auto mask  = ring_size - 1;
    const auto first = index & mask;
    if(packets != ring + first || first + count <= ring_size) return packets;

    storage.clear();
    storage.reserve(count);
    for(uint64_t i = 0; i < count; ++i)
        storage.emplace_back(ring[(index + i) & mask]);
    return storage.data();
}
}  // namespace hsa
}  // namespace rocprofiler
