// This file is part of the AliceVision project.
// Copyright (c) 2023 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <aliceVision/depthMap_sycl/sycl/memory.hpp>

namespace aliceVision {
namespace depthMap {

/**
 * @class Device mipmap image
 * @brief Support class to maintain an image pyramid in gpu memory.
 */

class DeviceMipmapImage
{
  public:
    // constructor
    DeviceMipmapImage() = delete;

    // destructor
    ~DeviceMipmapImage() = default;

    // this class handles unique data, no copy constructor
    DeviceMipmapImage(DeviceMipmapImage const&) = delete;

    // this class handles unique data, no copy operator
    void operator=(DeviceMipmapImage const&) = delete;

    /**
     * @brief Create the DeviceMipmapImage from a device-sided image buffer.
     * @param[in] in_img_hmh the input image buffer in host memory
     * @param[in] minDownscale the first downscale level of the mipmap image (level 0)
     * @param[in] maxDownscale the last downscale level of the mipmap image
     * @param[inout] allocSuccess whether we had enough memory to complete the op
     * @param[in] queue the queue associated with the device
     * @param[inout] depends the event to synchronize after, which will be replaced with an event reppresenting the end of the construction
     */
    DeviceMipmapImage(const SyclHostMemoryHeap<SyclRGBA, 2>& in_img_hmh, int minDownscale, int maxDownscale, bool& allocSuccess, sycl::queue& queue, sycl::event& depends);

    /**
     * @brief Get the corresponding mipmap image level of the given downscale
     * @note throw if the given downscale is not contained in the mipmap image
     * @return corresponding mipmap image level
     */
    float getLevel(unsigned int downscale) const;

    /**
     * @brief Get the corresponding mipmap image level dimensions (width, height) of the given downscale.
     * @note throw if the given downscale is not contained in the mipmap image
     * @return corresponding mipmap image downscale level dimensions
     */
    SyclSize<2> getDimensions(unsigned int downscale) const;

    /**
     * @brief Get device mipmap image minimum (first) downscale level.
     * @return first level downscale factor (must be power of two)
     */
    inline unsigned int getMinDownscale() const { return _minDownscale; }

    /**
     * @brief Get device mipmap image maximum (last) downscale level.
     * @return last level downscale factor (must be power of two)
     */
    inline unsigned int getMaxDownscale() const { return _maxDownscale; }

    inline size_t getWidth() const { return _width; }
    inline size_t getHeight() const { return _height; }
    inline const SyclDeviceMemoryPitched<SyclRGBA, 2>& getImage() const { return mipmapImage; }
    inline SyclDeviceMemoryPitched<SyclRGBA, 2>& getImage() { return mipmapImage; }

  private:
    // private members

    SyclDeviceMemoryPitched<SyclRGBA, 2> mipmapImage;   //< texture in device memory
    unsigned int _minDownscale = 0;                     //< the min downscale factor (must be power of two), first downscale level
    unsigned int _maxDownscale = 0;                     //< the max downscale factor (must be power of two), last downscale level
    size_t _width = 0;                                  //< original image buffer width (no downscale)
    size_t _height = 0;                                 //< original image buffer height (no downscale)
};

class MipmapImageAccess
{
private:
    inline sycl::float2 textureToImageCoords(sycl::float2 tex_coords, unsigned int level) const {
        sycl::float2 offset{0};
        for(unsigned int downscale = 1; downscale<=level; downscale++)
        {
            tex_coords *= 0.5;
            if(downscale & 1)
            {
                // Odd downscale
                offset += sycl::float2(float(_width/2^(downscale-1)), 0);
            }
            else
            {
                // Even downscale
                offset += sycl::float2(0, float(_height/2^(downscale-1)));
            }
        }
        return tex_coords+offset;
    };
public:
    explicit MipmapImageAccess(const DeviceMipmapImage& owner) :
        _minDownscale(owner.getMinDownscale()),
        _maxDownscale(owner.getMaxDownscale()),
        _width(owner.getWidth()),
        _height(owner.getHeight()),
        mipmapAcc(SyclDevicePitchedAccess(owner.getImage()))
    {};

    /**
     * @brief Perform trilinear filtering between two levels
     * @param coords unnormalized xy + level to sample
     */
    inline const SyclRGBA trilin(sycl::float2 coords, float level) const {
        const float levelUp = sycl::floor(level);
        const float levelDown = sycl::ceil(level);

        const SyclRGBA valueUp = mipmapAcc.sample_lin(textureToImageCoords(coords, int(levelUp)));
        const SyclRGBA valueDown = mipmapAcc.sample_lin(textureToImageCoords(coords, int(levelDown)));

        return sycl::mix(valueUp, valueDown, level-levelUp);
    }

private:
    // private members

    const unsigned int _minDownscale = 0;                    //< the min downscale factor (must be power of two), first downscale level
    const unsigned int _maxDownscale = 0;                    //< the max downscale factor (must be power of two), last downscale level
    const unsigned int _levels = 0;                          //< the number of downscale levels in the mipmapped array
    const size_t _width = 0;                                 //< original image buffer width (no downscale)
    const size_t _height = 0;                                //< original image buffer height (no downscale)
    const SyclDevicePitchedAccess<SyclRGBA, 2> mipmapAcc;    //< accessor in device memory
};

}  // namespace depthMap
}  // namespace aliceVision
