// This file is part of the AliceVision project.
// Copyright (c) 2017 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <sycl/sycl.hpp>

namespace aliceVision {
namespace depthMap {

/**
* @brief
* @param[sycl::uint2] dims size of 2D image
* @param[sycl::uint2] coords coordinates
* @return
*/
inline size_t get2DAddress(sycl::uint2 dims, sycl::uint2 coords)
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
inline size_t get3DAddress(sycl::uint3 dims, sycl::uint3 coords)
{
    // The unusual memory layout is so that we can use memcpy to extract ZX slices
    // This functionality is used in seviceSimilarityVolume.cpp -> sycl_volumeAggregatePath
    return coords.x()+
        coords.z()*dims.x()+
        coords.y()*dims.z();
}

} // namespace depthMap
} // namespace aliceVision

