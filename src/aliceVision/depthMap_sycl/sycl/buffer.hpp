// This file is part of the AliceVision project.
// Copyright (c) 2017 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <sycl/sycl.hpp>
#include <aliceVision/depthMap/BufPtr.hpp>

namespace aliceVision {
namespace depthMap {

/**
* @brief
* @param[int] ptr
* @param[int] pitch raw length of a line in bytes
* @param[int] x
* @param[int] y
* @return
*/
template <typename T>
inline T* get2DBufferAt(T* ptr, size_t pitch, size_t x, size_t y)
{
    return &(BufPtr<T>(ptr,pitch).at(x,y));
}

/**
* @brief
* @param[int] ptr
* @param[int] spitch raw length of a 2D array in bytes
* @param[int] pitch raw length of a line in bytes
* @param[int] x
* @param[int] y
* @return
*/
template <typename T>
inline T* get3DBufferAt(T* ptr, size_t spitch, size_t pitch, size_t x, size_t y, size_t z)
{
    return ((T*)(((char*)ptr) + z * spitch + y * pitch)) + x;
}

template <typename T>
inline const T* get3DBufferAt(const T* ptr, size_t spitch, size_t pitch, size_t x, size_t y, size_t z)
{
    return ((const T*)(((const char*)ptr) + z * spitch + y * pitch)) + x;
}

template <typename T>
inline T* get3DBufferAt(T* ptr, size_t spitch, size_t pitch, const sycl::int3& v)
{
    return get3DBufferAt(ptr, spitch, pitch, v.x(), v.y(), v.z());
}

template <typename T>
inline const T* get3DBufferAt(const T* ptr, size_t spitch, size_t pitch, const sycl::int3& v)
{
    return get3DBufferAt(ptr, spitch, pitch, v.x(), v.y(), v.z());
}

inline float multi_fminf(float a, float b, float c)
{
    return sycl::fmin(sycl::fmin(a, b), c);
}

inline float multi_fminf(float a, float b, float c, float d)
{
    return sycl::fmin(sycl::fmin(a, b), sycl::fmin(c, d));
}

} // namespace depthMap
} // namespace aliceVision

