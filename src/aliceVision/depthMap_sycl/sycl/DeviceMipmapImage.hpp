// This file is part of the AliceVision project.
// Copyright (c) 2023 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <aliceVision/depthMap_sycl/sycl/divUp.hpp>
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
     */
    DeviceMipmapImage(const SyclHostMemoryHeap<sycl::float4, 2>& in_img_hmh, int minDownscale, int maxDownscale, bool& allocSuccess, sycl::queue& queue);

    /**
     * @brief Get the corresponding mipmap image level of the given downscale
     * @note throw if the given downscale is not contained in the mipmap image
     * @note works for non-pow2 downscales, performs floating-point logarithm
     * @return corresponding mipmap image level
     */
    float getLevel(unsigned int downscale) const;

    /**
     * @brief Get the corresponding mipmap image level of the given downscale
     * @note throw if the given downscale is not contained in the mipmap image
     * @note assumes that downscale is a power of two, performs interger logarithm
     * @return corresponding mipmap image level
     */
    int getLevelInt(unsigned int downscale) const;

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
    inline unsigned int getLevels() const { return _levels; }
    inline const SyclDeviceMemoryPitched<SyclRGBA, 2>& getImage() const { return mipmapImage; }
    inline SyclDeviceMemoryPitched<SyclRGBA, 2>& getImage() { return mipmapImage; }

  private:
    // private members

    SyclDeviceMemoryPitched<SyclRGBA, 2> mipmapImage;   //< texture in device memory
    unsigned int _minDownscale;                         //< the min downscale factor (must be power of two), first downscale level
    unsigned int _maxDownscale;                         //< the max downscale factor (must be power of two), last downscale level
    unsigned int _levels;                               //< the total number of mipmap levels
    size_t _width;                                      //< original image buffer width (no downscale)
    size_t _height;                                     //< original image buffer height (no downscale)
};

class MipmapImageAccess
{
private:
    inline sycl::uint2 getOffsetForLevel(unsigned int level) const {
        unsigned int xoffset = 0;
        unsigned int yoffset = 0;
        for(unsigned int downscale = 0; downscale<level; downscale++)
        {
            if(downscale & 1)
            {
                // Odd downscale
                xoffset += divUp(uint(_width), 1<<(downscale)); // 1<<downscale = 2**downscale
            }
            else
            {
                // Even downscale
                yoffset += divUp(uint(_height), 1<<(downscale));
            }
        }
        return sycl::uint2(xoffset, yoffset);
    }

    inline sycl::float2 textureToImageCoords(sycl::float2 tex_coords, unsigned int level) const {
        tex_coords *= sycl::exp2(-float(level)); // tex_coords *= 0.5^level
        return tex_coords+getOffsetForLevel(level).convert<float>();
    };

public:
    explicit MipmapImageAccess(const DeviceMipmapImage& owner) :
        _levels(owner.getLevels()),
        _width(owner.getWidth()),
        _height(owner.getHeight()),
        imgAcc(SyclDevicePitchedAccess(owner.getImage()))
    {};

    /**
     * @brief Perform trilinear filtering between two levels
     * @param coords unnormalized xy
     * @param level level to sample
     */
    inline const SyclRGBA trilin(sycl::float2 coords, float level) const {
        if (level >= _levels) return imgAcc.sample_lin(textureToImageCoords(coords, _levels));
        else if (level <= 0.f) return imgAcc.sample_lin(textureToImageCoords(coords, 0.f));
        else [[likely]]
        {
            const float levelUp = sycl::floor(level);
            const float levelDown = sycl::ceil(level);

            const SyclRGBA valueUp = imgAcc.sample_lin(textureToImageCoords(coords, int(levelUp)));
            const SyclRGBA valueDown = imgAcc.sample_lin(textureToImageCoords(coords, int(levelDown)));

            return sycl::mix(valueUp, valueDown, level-levelUp);
        }
    }

    /**
     * @brief Return reference to particular pixel at particular level
     * @param coords unnormalized xy *Already scaled to particular level*
     * @param level level to sample
     */
    inline SyclRGBA& operator()(sycl::uint2 coords, int level) const {
        return imgAcc(coords+getOffsetForLevel(level));
    }

private:
    // private members
    const unsigned int _levels;                              //< downscale levels
    const unsigned int _width;                               //< original image buffer width (no downscale)
    const unsigned int _height;                              //< original image buffer height (no downscale)
    const SyclDevicePitchedAccess<SyclRGBA, 2> imgAcc;       //< accessor in device memory
};

}  // namespace depthMap
}  // namespace aliceVision
