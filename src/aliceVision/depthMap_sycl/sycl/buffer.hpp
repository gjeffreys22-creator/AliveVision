// This file is part of the AliceVision project.
// Copyright (c) 2017 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <sycl/sycl.hpp>

namespace aliceVision {
namespace depthMap {

template<int Dim>
inline size_t getAddress(const sycl::vec<uint, Dim>& dims, const sycl::vec<uint, Dim>& coords) { static_assert(false, "Implemented only for 2 and 3 dimensions"); };

/**
* @brief
* @param[sycl::uint2] dims size of 2D image
* @param[sycl::uint2] coords coordinates
* @return
*/
template<>
inline size_t getAddress<2>(const sycl::uint2& dims, const sycl::uint2& coords)
{
    return coords.x()+
        coords.y()*dims.x();
}

/**
* @brief
* @param[sycl::uint3] dims size of 3D volume
* @param[sycl::uint3] coords coordinates
* @return
*/
template<>
inline size_t getAddress<3>(const sycl::uint3& dims, const sycl::uint3& coords)
{
    return coords.x()+
        coords.y()*dims.x()+
        coords.z()*dims.x()*dims.y();
}

} // namespace depthMap
} // namespace aliceVision

