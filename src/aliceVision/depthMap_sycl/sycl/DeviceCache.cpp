// This file is part of the AliceVision project.
// Copyright (c) 2022 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#include "DeviceCache.hpp"

#include <aliceVision/system/Logger.hpp>
#include <aliceVision/depthMap_sycl/sycl/CameraParams.hpp>
#include <aliceVision/depthMap_sycl/sycl/matrix.hpp>
//#include <aliceVision/depthMap_sycl/sycl/imageProcessing/deviceGaussianFilter.hpp>

// maximum pre-computed Gaussian scales
#define DEVICE_MAX_DOWNSCALE (MAX_CONSTANT_GAUSS_SCALES - 1)

namespace aliceVision {
namespace depthMap {

void DeviceCache::clear(const sycl::queue& queue)
{
    // get the current device id
    const uintptr_t ptr = (uintptr_t)(&queue);

    // erase SingleDeviceCache data (if it exists)
    _cachePerDevice.erase(ptr);
}

DeviceCache::SingleDeviceCache& DeviceCache::getCurrentDeviceCache(const sycl::queue& queue)
{
    // get the current device id
    const uintptr_t ptr = (uintptr_t)(&queue);

    // find the current SingleDeviceCache
    auto it = _cachePerDevice.find(ptr);

    // check found
    if (it == _cachePerDevice.end())
    {
        it = _cachePerDevice.emplace(std::piecewise_construct,
                                     std::forward_as_tuple(ptr),
                                     std::forward_as_tuple()
                                     ).first;
    }

    // return current SingleDeviceCache reference
    return it->second;
}

sycl::event DeviceCache::addMipmapImage(int camId,
                                        int minDownscale,
                                        int maxDownscale,
                                        mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>& imageCache,
                                        const mvsUtils::MultiViewParams& mp,
                                        bool& allocSuccess,
                                        sycl::queue& queue, sycl::event prerequisite)
{
    // get current device cache
    SingleDeviceCache& currentDeviceCache = getCurrentDeviceCache(queue);

    // get view id for logs
    const IndexT viewId = mp.getViewId(camId);

    // check if the camera is already in cache
    auto mipmap_ctd = currentDeviceCache.mipmaps_ctd.find(camId);
    if (mipmap_ctd != currentDeviceCache.mipmaps_ctd.end())
    {
        ALICEVISION_LOG_TRACE("Add mipmap image on device cache: already on cache (id: " << camId << ", view id: " << viewId << ").");
        mipmap_ctd->second.second++; // aument user counter
        return prerequisite;  // nothing else to do, return noop
    }

    ALICEVISION_LOG_TRACE("Add mipmap image on device cache (id: " << camId << ", view id: " << viewId << ").");

    // get image buffer
    mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>::ImgSharedPtr img = imageCache.getImg_sync(camId);

    // allocate the full size device-sided image buffer
    SyclSize<2> imgSize(img->width(), img->height());
    SyclHostMemoryHeap<SyclRGBA, 2> img_hmh(imgSize, queue);

    // copy image from imageCache to SYCL device-side image buffer
#pragma omp parallel for
    for (int y = 0; y < imgSize.y(); ++y)
    {
        for (int x = 0; x < imgSize.x(); ++x)
        {
            const image::RGBAfColor& floatRGBA = (*img)(y, x);
            SyclRGBA& syclRGBA = img_hmh(x, y);

#ifdef ALICEVISION_DEPTHMAP_TEXTURE_USE_HALF
            // explicit float to half conversion
            syclRGBA.r() = sycl::half(floatRGBA.r() * 255.0f);
            syclRGBA.g() = sycl::half(floatRGBA.g() * 255.0f);
            syclRGBA.b() = sycl::half(floatRGBA.b() * 255.0f);
            syclRGBA.a() = sycl::half(floatRGBA.a() * 255.0f);
#else
            syclRGBA.r() = floatRGBA.r() * 255.0f;
            syclRGBA.g() = floatRGBA.g() * 255.0f;
            syclRGBA.b() = floatRGBA.b() * 255.0f;
            syclRGBA.a() = floatRGBA.a() * 255.0f;
#endif
        }
    }

    ALICEVISION_LOG_DEBUG("Calling nonexistent constructor");
    currentDeviceCache.mipmaps_ctd.emplace(
        std::piecewise_construct,
        std::forward_as_tuple(camId),
        std::forward_as_tuple(
            std::piecewise_construct,
            std::forward_as_tuple(img_hmh, minDownscale, maxDownscale, allocSuccess, queue, prerequisite),
            std::forward_as_tuple(1)));
    return prerequisite;
}

const DeviceMipmapImage& DeviceCache::requestMipmapImage(int camId, const mvsUtils::MultiViewParams& mp, const sycl::queue& queue)
{
    // get current device cache
    SingleDeviceCache& currentDeviceCache = getCurrentDeviceCache(queue);

    // get view id for logs
    const IndexT viewId = mp.getViewId(camId);

    ALICEVISION_LOG_TRACE("Request mipmap image on device cache (id: " << camId << ", view id: " << viewId << ").");

    // check if the mipmap image is in the cache
    auto mipmap_ctd = currentDeviceCache.mipmaps_ctd.find(camId);
    if (mipmap_ctd == currentDeviceCache.mipmaps_ctd.end())
        ALICEVISION_THROW_ERROR("Request mipmap image on device cache: Not found (id: " << camId << ", view id: " << viewId << ").")

    // return the cached device mipmap image
    return mipmap_ctd->second.first;
}

}  // namespace depthMap
}  // namespace aliceVision
