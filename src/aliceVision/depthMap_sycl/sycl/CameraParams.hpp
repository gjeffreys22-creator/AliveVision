// This file is part of the AliceVision project.
// Copyright (c) 2025 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <sycl/sycl.hpp>

#include <aliceVision/mvsUtils/MultiViewParams.hpp>
#include <aliceVision/depthMap_sycl/sycl/matrix.hpp>

namespace aliceVision {
namespace depthMap {

struct CameraParams
{
    sycl::marray<float, 12> P;
    sycl::marray<float, 9> iP;
    sycl::marray<float, 9> R;
    sycl::marray<float, 9> iR;
    sycl::marray<float, 9> K;
    sycl::marray<float, 9> iK;
    sycl::float3 C;
    sycl::float3 XVect;
    sycl::float3 YVect;
    sycl::float3 ZVect;
};

inline void fillCameraParameters(CameraParams& cameraParameters_h, int camId, int downscale, const mvsUtils::MultiViewParams& mp)
{
    Matrix3x3 scaleM;
    scaleM.m11 = 1.0 / float(downscale);
    scaleM.m12 = 0.0;
    scaleM.m13 = 0.0;
    scaleM.m21 = 0.0;
    scaleM.m22 = 1.0 / float(downscale);
    scaleM.m23 = 0.0;
    scaleM.m31 = 0.0;
    scaleM.m32 = 0.0;
    scaleM.m33 = 1.0;

    Matrix3x3 K = scaleM * mp.KArr[camId];
    Matrix3x3 iK = K.inverse();
    Matrix3x4 P = K * (mp.RArr[camId] | (Point3d(0.0, 0.0, 0.0) - mp.RArr[camId] * mp.CArr[camId]));
    Matrix3x3 iP = mp.iRArr[camId] * iK;

    cameraParameters_h.C.x() = mp.CArr[camId].x;
    cameraParameters_h.C.y() = mp.CArr[camId].y;
    cameraParameters_h.C.z() = mp.CArr[camId].z;

    cameraParameters_h.P[0] = P.m11;
    cameraParameters_h.P[1] = P.m21;
    cameraParameters_h.P[2] = P.m31;
    cameraParameters_h.P[3] = P.m12;
    cameraParameters_h.P[4] = P.m22;
    cameraParameters_h.P[5] = P.m32;
    cameraParameters_h.P[6] = P.m13;
    cameraParameters_h.P[7] = P.m23;
    cameraParameters_h.P[8] = P.m33;
    cameraParameters_h.P[9] = P.m14;
    cameraParameters_h.P[10] = P.m24;
    cameraParameters_h.P[11] = P.m34;

    cameraParameters_h.iP[0] = iP.m11;
    cameraParameters_h.iP[1] = iP.m21;
    cameraParameters_h.iP[2] = iP.m31;
    cameraParameters_h.iP[3] = iP.m12;
    cameraParameters_h.iP[4] = iP.m22;
    cameraParameters_h.iP[5] = iP.m32;
    cameraParameters_h.iP[6] = iP.m13;
    cameraParameters_h.iP[7] = iP.m23;
    cameraParameters_h.iP[8] = iP.m33;

    cameraParameters_h.R[0] = mp.RArr[camId].m11;
    cameraParameters_h.R[1] = mp.RArr[camId].m21;
    cameraParameters_h.R[2] = mp.RArr[camId].m31;
    cameraParameters_h.R[3] = mp.RArr[camId].m12;
    cameraParameters_h.R[4] = mp.RArr[camId].m22;
    cameraParameters_h.R[5] = mp.RArr[camId].m32;
    cameraParameters_h.R[6] = mp.RArr[camId].m13;
    cameraParameters_h.R[7] = mp.RArr[camId].m23;
    cameraParameters_h.R[8] = mp.RArr[camId].m33;

    cameraParameters_h.iR[0] = mp.iRArr[camId].m11;
    cameraParameters_h.iR[1] = mp.iRArr[camId].m21;
    cameraParameters_h.iR[2] = mp.iRArr[camId].m31;
    cameraParameters_h.iR[3] = mp.iRArr[camId].m12;
    cameraParameters_h.iR[4] = mp.iRArr[camId].m22;
    cameraParameters_h.iR[5] = mp.iRArr[camId].m32;
    cameraParameters_h.iR[6] = mp.iRArr[camId].m13;
    cameraParameters_h.iR[7] = mp.iRArr[camId].m23;
    cameraParameters_h.iR[8] = mp.iRArr[camId].m33;

    cameraParameters_h.K[0] = K.m11;
    cameraParameters_h.K[1] = K.m21;
    cameraParameters_h.K[2] = K.m31;
    cameraParameters_h.K[3] = K.m12;
    cameraParameters_h.K[4] = K.m22;
    cameraParameters_h.K[5] = K.m32;
    cameraParameters_h.K[6] = K.m13;
    cameraParameters_h.K[7] = K.m23;
    cameraParameters_h.K[8] = K.m33;

    cameraParameters_h.iK[0] = iK.m11;
    cameraParameters_h.iK[1] = iK.m21;
    cameraParameters_h.iK[2] = iK.m31;
    cameraParameters_h.iK[3] = iK.m12;
    cameraParameters_h.iK[4] = iK.m22;
    cameraParameters_h.iK[5] = iK.m32;
    cameraParameters_h.iK[6] = iK.m13;
    cameraParameters_h.iK[7] = iK.m23;
    cameraParameters_h.iK[8] = iK.m33;

    cameraParameters_h.XVect = sycl::normalize(M3x3mulV3(cameraParameters_h.iR, sycl::float3(1.f, 0.f, 0.f)));

    cameraParameters_h.YVect = sycl::normalize(M3x3mulV3(cameraParameters_h.iR, sycl::float3(0.f, 1.f, 0.f)));

    cameraParameters_h.ZVect = sycl::normalize(M3x3mulV3(cameraParameters_h.iR, sycl::float3(0.f, 0.f, 1.f)));
}

}  // namespace depthMap
}  // namespace aliceVision
