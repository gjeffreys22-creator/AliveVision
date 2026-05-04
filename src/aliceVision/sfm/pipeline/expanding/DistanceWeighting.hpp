// This file is part of the AliceVision project.
// Copyright (c) 2026 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <aliceVision/sfmData/SfMData.hpp>

namespace aliceVision {
namespace sfm {

/**
 * @brief Compute per-observation weights from 2D spatial distribution in each view.
 *
 * For each view, observations are weighted according to the distance to their local
 * neighborhood (k-NN in image space). Views with very few observations use uniform
 * weights. The computed weights are written in place into each observation.
 *
 * @param sfmData SfM scene whose landmark observations are updated in place.
 * @return true if the weighting pass completed.
 */
bool weightObservationsFromDistance(sfmData::SfMData & sfmData);

}
}