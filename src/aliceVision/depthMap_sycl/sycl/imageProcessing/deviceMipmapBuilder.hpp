// This file is part of the AliceVision project.
// Copyright (c) 2026 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

//template<int TRadius>
static constexpr int TRadius = 2;
sycl::event sycl_mipmapBuildNextLevel(DeviceMipmapImage& mipmapImage,
                                      unsigned int downscale,
                                      sycl::queue& queue, sycl::event prerequisite)
{
    // consts we can calculate outside of the kernel
    const int level = mipmapImage.getLevelInt(downscale);

    const SyclSize<2> size_h = mipmapImage.getDimensions(downscale);
    const sycl::uint2 size = sycl::uint2(size_h.x(), size_h.y());
    //const SyclSize<2> size_prev_h = mipmapImage.getDimensions(downscale/2);
    const sycl::uint2 size_prev = sycl::uint2(size.x(), size.y());

    // Accessors
    const MipmapImageAccess mipmapAcc{mipmapImage};

    // Kernel submission
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(prerequisite);

        h.parallel_for(sycl::range<2>(size_h.x(), size_h.y()), [=](auto idx) {
            sycl::float4 sumColor = sycl::float4(0.0f);
            float sumFactor = 0.0f;
            const sycl::uint2 coords = sycl::uint2(idx[0], idx[1]);

            for(int i = -TRadius; i <= TRadius; i++)
            {

                for(int j = -TRadius; j <= TRadius; j++)
                {
                    // Local offset
                    const sycl::int2 offset = sycl::int2(i, j);

                    // sample coordinates (double as previous level is twice the size)
                    const sycl::uint2 uv = sycl::clamp(
                        ((coords * 2).convert<int>() + offset).convert<uint>(),
                        sycl::uint2(0),
                        size_prev
                        ); // clamp to avoid out-of-bounds

                    // domain factor
                    const float factor = getGauss(1, i + TRadius) * getGauss(1, j + TRadius);

                    // current pixel color
                    const sycl::float4 color = mipmapAcc(uv, level-1).convert<float>();

                    // sum color
                    sumColor += color * factor;

                    // sum factor
                    sumFactor += factor;
                }
            }

            const SyclRGBA out = (sumColor / sumFactor).convert<SyclRGBA::value_type>();
            mipmapAcc(coords, level) = out;
        });
    });
}

static const sycl::float4& deviceGetHostBufferRef(const sycl::float4* buf, sycl::uint2 size, sycl::int2 coords)
{
    return *(buf + coords.y()*size.y() + coords.x());
}

sycl::event sycl_mipmapFirstLevelCopy(const SyclHostMemoryHeap<sycl::float4, 2>& in_img_hmh,
                                      DeviceMipmapImage& mipmapImage,
                                      uint downscale,
                                      sycl::queue& queue, sycl::event prerequisite)
{
    if (downscale>=MAX_CONSTANT_GAUSS_SCALES) ALICEVISION_THROW_ERROR("Do not have constants for initial downscale for mipmap image (likely because it is too high). Lower the downscale factor or recompile AliceVision with a higher value of MAX_CONSTANT_GAUSS_SCALES (current value: " << stringifyMacro(MAX_CONSTANT_GAUSS_SCALES) << ")");

    // consts we can calculate outside of the kernel
    const int level = mipmapImage.getLevelInt(downscale);
    //const float s = float(downscale)*0.5f;
    const SyclSize<2> size_h = mipmapImage.getDimensions(downscale);
    const sycl::uint2 size = sycl::uint2(size_h.x(), size_h.y());

    const bool computeDownscale = downscale>1;

    // Accessors/host mapped image properties
    const MipmapImageAccess mipmapAcc{mipmapImage};
    const sycl::float4* in_img_buf = in_img_hmh.getBuffer();
    const SyclSize<2> in_img_size_h = in_img_hmh.getSize();
    const sycl::uint2 in_img_size = sycl::uint2(in_img_size_h.x(), in_img_size_h.y());

    // Kernel submission
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(prerequisite);

        h.parallel_for(sycl::range<2>(size_h.x(), size_h.y()), [=](auto idx) {
            sycl::uint2 coords = sycl::uint2(idx[0], idx[1]);

            sycl::float4 inPix{0};
            if(computeDownscale)
            {
                // compute gausian blur
                float sumFactor = 0.0f;

                for(int i = -downscale; i <= downscale; i++) // Note: gausian radius is downscale level
                {
                    for(int j = -downscale; j <= downscale; j++)
                    {
                        const sycl::float4 sampPix = deviceGetHostBufferRef(in_img_buf, in_img_size, (coords * downscale).convert<int>() + sycl::int2(j, i));
                        const float factor = getGauss(downscale - 1, i + downscale) *
                            getGauss(downscale - 1, j + downscale); // domain factor

                        inPix += sampPix * factor;
                        sumFactor += factor;
                    }
                }
                inPix /= sumFactor;
            }
            else
            {
                inPix = deviceGetHostBufferRef(in_img_buf, in_img_size, coords.convert<int>());
            }
            // compute output CIELAB
            // RGB(0, 1) to XYZ(0, 1) to CIELAB(0, 255)
            const sycl::float3 flab = xyz2lab(rgb2xyz(sycl::float3(inPix.r(), inPix.g(), inPix.b())));

            mipmapAcc(coords, level) = SyclRGBA(flab.x(), flab.y(), flab.z(), inPix.a());
        });
    });
}
