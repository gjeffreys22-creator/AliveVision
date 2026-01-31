// This file is part of the AliceVision project.
// Copyright (c) 2022 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#include "DeviceCache.hpp"

#include <aliceVision/system/Logger.hpp>
#include <aliceVision/depthMap_sycl/sycl/CameraParams.hpp>
#include <aliceVision/depthMap_sycl/sycl/matrix.hpp>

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

void DeviceCache::addMipmapImage(int camId,
                                 int minDownscale,
                                 int maxDownscale,
                                 mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>& imageCache,
                                 const mvsUtils::MultiViewParams& mp,
                                 bool& allocSuccess,
                                 sycl::queue& queue)
{
    if (not allocSuccess) return;
    // Used for debug messages
    const auto deviceName = queue.get_device().get_info<sycl::info::device::name>();

    // get current device cache
    SingleDeviceCache& currentDeviceCache = getCurrentDeviceCache(queue);

    // get view id for logs
    const IndexT viewId = mp.getViewId(camId);

    // check if the camera is already in cache
    auto mipmap_ctd = currentDeviceCache.mipmaps_ctd.find(camId);
    if (mipmap_ctd != currentDeviceCache.mipmaps_ctd.end())
    {
        ALICEVISION_LOG_TRACE(deviceName << ": Add mipmap image on device cache: already on cache (id: " << camId << ", view id: " << viewId << ").");
        mipmap_ctd->second.second++; // aument user counter
        return;
    }

    ALICEVISION_LOG_TRACE(deviceName << ": Add mipmap image on device cache (id: " << camId << ", view id: " << viewId << ").");

    // get image buffer
    mvsUtils::ImagesCache<image::Image<image::RGBAfColor>>::ImgSharedPtr img = imageCache.getImg_sync(camId);

    // allocate the full size device-sided image buffer
    SyclSize<2> imgSize(img->width(), img->height());
    SyclHostMemoryHeap<sycl::float4, 2> img_hmh(imgSize, queue);

    /* copy image from imageCache to SYCL device-side image buffer
     * sycl::float4 and RGBA floating-point color should have the same memory layout
     * image::Image and SyclHostMemoryHeap both use row-major order
     */
    queue.memcpy(img->data(), img_hmh.getBuffer(), img_hmh.getUnitsTotal()*sizeof(image::RGBAfColor)).wait();

    currentDeviceCache.mipmaps_ctd.emplace(
        std::piecewise_construct,
        std::forward_as_tuple(camId),
        std::forward_as_tuple(
            std::piecewise_construct,
            std::forward_as_tuple(img_hmh, minDownscale, maxDownscale, allocSuccess, queue),
            std::forward_as_tuple(1)));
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

void DeviceCache::freeMipmapImage(int camId, sycl::queue& queue)
{
    // get current device cache
    SingleDeviceCache& currentDeviceCache = getCurrentDeviceCache(queue);

    // check if the mipmap image is in the cache
    auto mipmap_ctd = currentDeviceCache.mipmaps_ctd.find(camId);
    if (mipmap_ctd == currentDeviceCache.mipmaps_ctd.end())
    {
        ALICEVISION_LOG_INFO("WARNING: trying to remove nonexistent image from device cache. This shouldn't ever happen");
        return;
    }

    unsigned int userCount = --mipmap_ctd->second.second; // Decrement user counter
    if (userCount == 0) currentDeviceCache.mipmaps_ctd.erase(mipmap_ctd);
}


}  // namespace depthMap
}  // namespace aliceVision
