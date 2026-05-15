// This file is part of the AliceVision project.
// Copyright (c) 2026 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#include <aliceVision/sfm/pipeline/expanding/DistanceWeighting.hpp>
#include "nanoflann.hpp"

#include <algorithm>
#include <numeric>
#include <cmath>

namespace aliceVision {
namespace sfm {

struct PointCloud2D
{
    std::vector<sfmData::Observation *> pts;

    // ── mandatory nanoflann interface ──────────

    // Total number of points
    inline size_t kdtree_get_point_count() const { return pts.size(); }

    // Value of the d-th coordinate of the i-th point
    inline double kdtree_get_pt(const size_t idx, const size_t dim) const
    {
        return dim == 0 ? pts[idx]->getX() : pts[idx]->getY();
    }

    // Optional bounding-box computation (return false = let nanoflann compute it)
    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

bool weightObservationsFromDistance(sfmData::SfMData & sfmData)
{
    sfmData::Landmarks & landmarks = sfmData.getLandmarks();

    std::map<IndexT, PointCloud2D> perViewObservations;

    // Make list of landmark per view
    for (auto & [_, landmark] : landmarks)
    {
        for (auto & [idView, obs] : landmark.getObservations())
        {
            perViewObservations[idView].pts.push_back(&obs);
        }
    }

    // Loop per view
    for (auto & [idView, pointCloud] : perViewObservations)
    {
        // We want K = sqrt(N) where N is the size of the point cloud
        int N = pointCloud.pts.size();
        int K = std::max(1, static_cast<int>(sqrt(static_cast<double>(N)))); 

        if (N == 0)
        {
            continue;
        }

        if (N < 10)
        {
            for (size_t i = 0; i < N; ++i)
            {
                pointCloud.pts[i]->setWeight(1.0);
            }
            continue;
        }    

        using KDTree2D = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<double, PointCloud2D>, PointCloud2D, 2>;
        
        KDTree2D index(2, pointCloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
        index.buildIndex();

        std::vector<double> knnSquaredDistance(N);

        // Find the distance to the Kth nearest neighbor
        #pragma omp parallel
        {
            std::vector<unsigned int> indices(K);
            std::vector<double> sq_dists(K);

            #pragma omp for schedule(static)
            for (size_t i = 0; i < N; ++i)
            {
                const double query[2] = { pointCloud.pts[i]->getX(), pointCloud.pts[i]->getY() };
                index.knnSearch(query, K, indices.data(), sq_dists.data());
                knnSquaredDistance[i] = sq_dists[K - 1];
            }
        }

        
        // Compute median of distances
        std::vector<double> medianBuffer = knnSquaredDistance;
        const auto midIt = medianBuffer.begin() + (N / 2);
        std::nth_element(medianBuffer.begin(), midIt, medianBuffer.end());
        double squaredDistancesMedian = *midIt;
        
        // soft cap to avoid extreme weights for very isolated points
        for (size_t i = 0; i < N; ++i)
        {
            knnSquaredDistance[i] = knnSquaredDistance[i] / (knnSquaredDistance[i] + squaredDistancesMedian);
        }

        // Normalize so the mean is 1.
        const double meanNormalizedDistance = std::accumulate(knnSquaredDistance.begin(), knnSquaredDistance.end(), 0.0) / static_cast<double>(N);

        // Fallback to uniform weighting if the stats are incorrect
        if (squaredDistancesMedian < 1e-12 || meanNormalizedDistance < 1e-12)
        {
            for (size_t i = 0; i < N; ++i)
            {
                pointCloud.pts[i]->setWeight(1.0);
            }
            continue;
        }

        for (size_t i = 0; i < N; ++i)
        {
            knnSquaredDistance[i] /= meanNormalizedDistance;
            pointCloud.pts[i]->setWeight(knnSquaredDistance[i]);
        }        
    }

    return true;
}

}
}