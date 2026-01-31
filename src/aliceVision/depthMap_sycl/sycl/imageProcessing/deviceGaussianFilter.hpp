// This file is part of the AliceVision project.
// Copyright (c) 2018 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

//#include <aliceVision/depthMap_sycl/sycl/memory.hpp>

namespace aliceVision {
namespace depthMap {

#define MAX_CONSTANT_GAUSS_SCALES 10
#define MAX_CONSTANT_GAUSS_MEM_SIZE 120
#define stringifyMacro(int) #int

/*********************************************************************************
 * global / constant data structures
 *********************************************************************************/

// Wow is CPP constexpr verbose
static constexpr sycl::marray<unsigned int, MAX_CONSTANT_GAUSS_SCALES> gaussianArrayOffset = [] () constexpr {
    constexpr std::pair<sycl::marray<unsigned int, MAX_CONSTANT_GAUSS_SCALES>, int> constructionResult = [] () constexpr {
        sycl::marray<unsigned int, MAX_CONSTANT_GAUSS_SCALES> gaussianArrayOffset{};

        int sumSizes = 0;

        for(int scale = 0; scale < MAX_CONSTANT_GAUSS_SCALES; ++scale)
        {
            gaussianArrayOffset[scale] = sumSizes;
            const int radius = scale + 1;
            const int size = 2 * radius + 1;
            sumSizes += size;
        }
        return std::pair(gaussianArrayOffset, sumSizes);
    } ();

    static_assert(constructionResult.second <= MAX_CONSTANT_GAUSS_MEM_SIZE, "Programming error: too little memory reserved for " stringifyMacro(MAX_CONSTANT_GAUSS_SCALES) " Gaussian kernels. Enlarge MAX_CONSTANT_GAUSS_MEM_SIZE and recompile.");

    return constructionResult.first;
 } ();

#if __cplusplus==202602L // Not available yet
static constexpr sycl::marray<float, MAX_CONSTANT_GAUSS_MEM_SIZE> gaussianArray = [] () constexpr {
#else
static const sycl::marray<float, MAX_CONSTANT_GAUSS_MEM_SIZE> gaussianArray = [] () { // std::expf isn't constexpr yet
#endif
    sycl::marray<float, MAX_CONSTANT_GAUSS_MEM_SIZE> gaussianArray;

    for(int scale = 0; scale < MAX_CONSTANT_GAUSS_SCALES; ++scale)
    {
        const int radius = scale + 1;
        const float delta  = 1.0f;
        const int size   = 2 * radius + 1;

        for(int idx = 0; idx < size; idx++)
        {
            int x = idx - radius;
            gaussianArray[gaussianArrayOffset[scale]+idx] = std::expf(-(x * x) / (2 * delta * delta));
        }
    }

    return gaussianArray;
 }();

inline float getGauss(int scale, int idx) { return gaussianArray[gaussianArrayOffset[scale] + idx]; }

}  // namespace depthMap
}  // namespace aliceVision
