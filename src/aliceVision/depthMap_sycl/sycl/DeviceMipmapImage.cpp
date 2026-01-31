// This file is part of the AliceVision project.
// Copyright (c) 2023 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#include "DeviceMipmapImage.hpp"

//#include <aliceVision/depthMap_sycl/sycl/imageProcessing/colorConversion.hpp>
//#include <aliceVision/depthMap_sycl/sycl/imageProcessing/gaussianFilter.hpp>
//#include <aliceVision/depthMap_sycl/sycl/imageProcessing/mipmappedArray.hpp>

namespace aliceVision {
namespace depthMap {

DeviceMipmapImage::DeviceMipmapImage(const SyclHostMemoryHeap<SyclRGBA, 2>& in_img_hmh, int minDownscale, int maxDownscale, bool& allocSuccess, sycl::queue& queue) :
    mipmapImage(
                [&]{
                    SyclSize<2> size{};
                    size[0] = divideRoundUp(in_img_hmh.getSize().x(), size_t(minDownscale));
                    size[1] = divideRoundUp(in_img_hmh.getSize().y()*3, size_t(minDownscale*2));
                    return size;
                }(),
                allocSuccess,
                queue),
    _minDownscale(minDownscale),
    _maxDownscale(maxDownscale),
    _width(in_img_hmh.getSize().x()),
    _height(in_img_hmh.getSize().y()),
    _levels(std::log2(maxDownscale / minDownscale) + 1)
{
    sycl::event sync{};

    // initial host to device copy, with color conversion into CIELAB and possible downscale
    sync = sycl_mipmapFirstLevelCopy(in_img_hmh, mipmapImage, _minDownscale, queue, sync);

    for (int d = minDownscale*2; d <= maxDownscale; d *= 2)
    {
        // build next level in device memory
        sync = sycl_mipmapBuildNextLevel(mipmapImage, d, queue, sync);
    }
    sync.wait();
}

float DeviceMipmapImage::getLevel(unsigned int downscale) const
{
    // check given downscale
    if (downscale < _minDownscale || downscale > _maxDownscale)
        ALICEVISION_THROW_ERROR("Cannot get device mipmap image level (downscale: " << downscale << "): out of bounds");

    return std::log2(float(downscale) / float(_minDownscale));
}

SyclSize<2> DeviceMipmapImage::getDimensions(unsigned int downscale) const
{
    // check given downscale
    if (downscale < _minDownscale || downscale > _maxDownscale)
        ALICEVISION_THROW_ERROR("Cannot get device mipmap image level dimensions (downscale: " << downscale << "): out of bounds");

    return SyclSize<2>(divideRoundUp(int(_width), int(downscale)), divideRoundUp(int(_height), int(downscale)));
}

}  // namespace depthMap
}  // namespace aliceVision
