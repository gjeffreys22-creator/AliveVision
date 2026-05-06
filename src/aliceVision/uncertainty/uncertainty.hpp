// This file is part of the AliceVision project.
// Copyright (c) 2026 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <aliceVision/sfmData/SfMData.hpp>
#include <aliceVision/system/Logger.hpp>
#include <aliceVision/utils/scope.hpp>
#include <aliceVision/uncertainty/magma.hpp>

#include <Eigen/Sparse>
#include <map>
#include <vector>
#include <limits>

#include "uncertainty_kernels.hpp"

namespace aliceVision 
{
namespace uncertainty
{



/**
 * @brief Compute the pseudoinverse of J^T J via CPU-side SVD (dense, exact).
 *
 * Intended for small-to-medium systems where an exact pseudoinverse is needed,
 * e.g. to handle the gauge freedom of the reconstruction without regularization.
 *
 * Algorithm:
 *  1. Form the normal matrix A = J^T J  (numParams x numParams, dense).
 *  2. Compute the full SVD  A = U S V^T  via LAPACK dgesvd.
 *  3. Threshold singular values: s_i^+ = 1/s_i if s_i > 1e-12, else 0.
 *     This suppresses the 7-dimensional gauge null space (3 translation +
 *     3 rotation + 1 scale) and any other numerical near-zero directions.
 *  4. Assemble  A^+ = V S^+ U^T  via BLAS dgemm.
 *
 * The result stored in @p inverse is the Moore-Penrose pseudoinverse of J^T J,
 * which equals the covariance matrix of the parameters in the observable
 * (gauge-fixed) subspace.
 *
 * @tparam Derived      Eigen dense matrix expression type.
 * @param[out] inverse  Pseudoinverse of J^T J (numParams x numParams).
 *                      Must be pre-allocated to the correct size before calling.
 * @param[in]  jacobian The residual Jacobian J (residuals x numParams, dense).
 * @return true on success; false if LAPACK reports an error (logged internally).
 */
template<typename Derived>
bool computeDenseHessianInverse(Eigen::MatrixXd & inverse, const Eigen::MatrixBase<Derived> & jacobian)
{
    using DRMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using DRVector = Eigen::Vector<double, Eigen::Dynamic>;
    
    DRMatrix JtJ = jacobian.transpose() * jacobian;
    DRMatrix copy = JtJ;

    
    int numParameters = JtJ.rows();
    int lwork = numParameters*numParameters + 3*numParameters + 2*numParameters * 32;;
	std::vector<double> hwork(lwork);

    DRVector sv(numParameters);
    DRMatrix U(numParameters, numParameters);
    DRMatrix Vt(numParameters, numParameters);
    
    magma_int_t err;
    lapackf77_dgesvd(
        lapack_vec_const(MagmaAllVec),
        lapack_vec_const(MagmaAllVec),
        &numParameters,
        &numParameters,
        JtJ.data(),
        &numParameters,
        sv.data(),
        U.data(),
        &numParameters,
        Vt.data(),
        &numParameters,
        hwork.data(),
        &lwork,
        &err);

    if (err)
    {
        ALICEVISION_LOG_ERROR("lapackf77_dgesvd");
        ALICEVISION_LOG_ERROR(magma_strerror(err));
        return false;
    }


    for (int i = 0; i < numParameters; ++i) 
    {
		for (int j = 0; j < numParameters; ++j)
        {
			U(i, j) *= (sv(j) < 1e-12) ? 0.0 : 1.0 / sv(j);
        }
	}
    

    double alpha = 1, beta = 0;
	blasf77_dgemm(
        lapack_trans_const(MagmaNoTrans), 
        lapack_trans_const(MagmaNoTrans), 
        &numParameters, 
        &numParameters, 
        &numParameters,
		&alpha, 
        U.data(), 
        &numParameters, 
        Vt.data(), 
        &numParameters, 
        &beta, 
        inverse.data(), 
        &numParameters);

    return true;
}

/**
 * @brief Compute an approximate inverse of the camera Schur-complement Hessian.
 *
 * See the implementation in uncertainty.cpp for a full mathematical description.
 * In brief:
 *  1. Regularize: Z = Hcc + lambda * I  (lambda chosen to ensure Z is SPD).
 *  2. Invert Z via GPU Cholesky (dpotrf + dpotri).
 *  3. Recover Hcc^{-1} via a Neumann series correction truncated at 19 terms:
 *       Hcc^{-1} \approx Z^{-1} + \sum_{i=1}^{19} [\lambda^i / (i-1)!] * Z^{-(i+1)}
 *     The series is evaluated on GPU using MAGMA dgemm; each term is conditionally
 *     accumulated based on a GPU-side convergence check with no CPU synchronization.
 *
 * @param[out] HccInverse  Approximate inverse of Hcc (n x n, symmetric).
 * @param[in]  Hcc         Camera Schur-complement Hessian (n x n, symmetric SPD after regularization).
 * @param[in]  queue       Active MAGMA queue (provides the CUDA stream used for all GPU operations).
 * @return true on success; false if GPU allocation fails or Cholesky detects a non-SPD matrix.
 */
bool computeHessianInverse(Eigen::MatrixXd & HccInverse, const Eigen::MatrixXd & Hcc, magma_queue_t queue);

/**
 * @brief Build the camera Schur-complement Hessian Hcc from the BA Jacobian.
 *
 * Given the full bundle-adjustment Jacobian J partitioned as:
 *
 *   J = [ Jc | Jp ]   (Jc: camera columns, Jp: point/landmark columns)
 *
 * the full Hessian is:
 *
 *   JtJ = [ U   W  ]   U = Jc^T Jc,  W = Jc^T Jp,  V = Jp^T Jp
 *         [ W^T V  ]
 *
 * The Schur complement (marginalizing out landmarks) is:
 *
 *   Hcc = U - W V^{-1} W^T
 *
 * V is block-diagonal (3x3 per landmark), so V^{-1} is computed per-landmark
 * via Cholesky (LLT). Each 3x3 block is inverted independently.
 *
 * The Jacobian is expected to be column-scaled by @p vectorScale before
 * accumulation, i.e. the effective Jacobian used is J * diag(vectorScale).
 * This scaling is applied element-wise during the sparse pass and must be
 * undone on the result by the caller.
 *
 * @tparam Derived        Row-major Eigen sparse matrix type.
 * @param[out] Hcc        Camera Schur-complement Hessian (camParams x camParams, symmetric).
 * @param[in]  vectorScale Per-column scale vector of length J.cols().
 * @param[in]  jacobian   Row-major sparse Jacobian (residuals x (camParams + landmarkParams)).
 * @param[in]  countCameras   Number of camera blocks (each contributes 6 parameters).
 * @param[in]  countLandmarks Number of landmark blocks (each contributes 3 parameters).
 * @return true on success.
 */
template<typename Derived>
bool computeHessianCameras(Eigen::MatrixXd & Hcc, const Eigen::VectorXd & vectorScale, const Derived & jacobian, size_t countCameras, size_t countLandmarks)
{
    int camBlocks = countCameras;
    int camParams = camBlocks * 6;
    int landmarkBlocks = countLandmarks;
    int landmarkParams = landmarkBlocks * 3;

    // Here we decompose JtJ = 
    // [U  W]
    // [Wt V]

    // U: dense cam×cam Schur complement accumulator (symmetric)
    Eigen::MatrixXd U = Eigen::MatrixXd::Zero(camParams, camParams);

    struct ResidualContrib {
        // Camera indexed jacobian
        std::vector<std::pair<int, Eigen::Matrix<double,6,1>>> gradientsCameras; 
        Eigen::Vector3d gradientPoint = Eigen::Vector3d::Zero();
    };

    struct LandmarkAccum {
        Eigen::Matrix3d V = Eigen::Matrix3d::Zero();
        std::vector<ResidualContrib> residuals;
    };

    // One LandmarkAccum per landmark
    std::vector<LandmarkAccum> landmarkAccumulators(landmarkBlocks);

    // Single O(nnz) pass over J rows
    for (int row = 0; row < jacobian.outerSize(); ++row)
    {
        std::map<int, Eigen::Matrix<double,6,1>> gradientsCameras;
        Eigen::Vector3d gradientPoint = Eigen::Vector3d::Zero();
        int lmIdx = -1;

        // Distribute the jacobian per block (camera / landmark)
        for (typename Derived::InnerIterator it(jacobian, row); it; ++it)
        {
            const int column = it.col();
            const double cellValue = it.value() * vectorScale(column);

            if (column < camParams)
            {
                // Compute initial column for camera
                // base is a multiple of 6 : It is the start column of the camera
                const int base = (column / 6) * 6;

                // Store the value for this camera
                gradientsCameras[base](column - base) = cellValue;
            }
            else
            {
                // Compute initial column for landmark
                const int localId = column - camParams;
                const int idx = localId / 3;
                const int base = idx * 3;
                
                // There is only one landmark per residual
                if (lmIdx < 0) 
                {
                    lmIdx = idx;
                }
                
                // Store the jacobian for the landmark
                gradientPoint(localId - base) = cellValue;
            }
        }

        if (gradientsCameras.empty() && lmIdx < 0)
        {
            continue;
        }

        // Landmark-only residual (e.g. position prior) — accumulate V only
        // Rank-1 updates to U: all pairs of camera blocks in this row
        for (auto & [base_i, cam_i] : gradientsCameras)
        {
            for (auto & [base_j, cam_j] : gradientsCameras)
            {
                U.block<6,6>(base_i, base_j).noalias() += cam_i * cam_j.transpose();
            }
        }

        if (lmIdx < 0)
        {
            continue;
        }

        auto & landmarkAccumulator = landmarkAccumulators[lmIdx];

        // Rank-1 update to V
        landmarkAccumulator.V.noalias() += gradientPoint * gradientPoint.transpose();

        // Store residual for Schur complement only if cameras are present
        // (landmark-only priors contribute to V but not to the cross-term W)
        if (!gradientsCameras.empty())
        {
            ResidualContrib rc;
            rc.gradientPoint = gradientPoint;
            for (auto & [base, cam] : gradientsCameras)
            {
                rc.gradientsCameras.emplace_back(base, cam);
            }

            landmarkAccumulator.residuals.push_back(std::move(rc));
        }
    }

    // U is symmetric — it was built by accumulating all (cam_i, cam_j) pairs
    // including cross-camera terms, so just symmetrize the full matrix
    U = U.selfadjointView<Eigen::Upper>();

    // Schur complement: S = U - sum_b W_b * V_b^{-1} * W_b^T
    Hcc = U;
    for (int b = 0; b < landmarkBlocks; ++b)
    {
        auto & landmarkAccumulator = landmarkAccumulators[b];
        if (landmarkAccumulator.residuals.empty()) 
        {
            continue;
        }

        Eigen::LLT<Eigen::Matrix3d> llt(landmarkAccumulator.V);

        for (const auto & ri : landmarkAccumulator.residuals)
        {
            const Eigen::Vector3d z_i = llt.solve(ri.gradientPoint);

            for (const auto & rj : landmarkAccumulator.residuals)
            {
                const double scale = rj.gradientPoint.dot(z_i);

                for (const auto & [base_i, cam_i] : ri.gradientsCameras)
                {
                    for (const auto & [base_j, cam_j] : rj.gradientsCameras)
                    {
                        Hcc.block<6,6>(base_i, base_j).noalias() -= scale * (cam_i * cam_j.transpose());
                    }
                }
            }
        }
    }

    return true;
}

/**
 * @brief Compute the covariance matrix of all camera parameters from the BA Jacobian.
 *
 * This is the top-level entry point. The full pipeline is:
 *
 *  1. **Column scaling**: normalize each Jacobian column by 1/||col|| so that
 *     all parameters live on a comparable scale. Degenerate columns (norm < 1e-12)
 *     are zeroed.
 *
 *  2. **Schur complement** (computeHessianCameras): build the scaled camera
 *     Hessian Hcc' = Dc * Hcc * Dc, where Dc = diag(invNorms[0..camParams-1]),
 *     by marginalizing out the landmark parameters.
 *
 *  3. **Inversion** (computeHessianInverse): compute Hcc'^{-1} on GPU via
 *     Cholesky + Neumann series correction.
 *
 *  4. **Unscaling**: recover the covariance in the original parameter units:
 *       Sigma_cc = Dc * Hcc'^{-1} * Dc
 *     (equivalent to Dc^{-1} * (Hcc'^{-1}) * Dc^{-1} composed with the
 *      scaling identity Dc^2 = Dc * Dc).
 *
 * The result @p covarianceCameras is a (6*countCameras) x (6*countCameras)
 * symmetric positive-semidefinite matrix. Rows/columns are ordered as
 * [cam_0 (6 params), cam_1 (6 params), ..., cam_{N-1} (6 params)].
 *
 * @note The gauge freedom (7 DOF: 3 translation + 3 rotation + 1 scale) is
 *       handled implicitly by the lambda regularization in computeHessianInverse.
 *       For gauge-invariant per-camera covariances, consider fixing the gauge
 *       explicitly before calling this function.
 *
 * @tparam Derived         Row-major Eigen sparse matrix type.
 * @param[out] covarianceCameras  Output covariance matrix (6*countCameras x 6*countCameras).
 * @param[in]  jacobian           Row-major sparse BA Jacobian.
 * @param[in]  countCameras       Number of cameras.
 * @param[in]  countLandmarks     Number of landmarks.
 * @return true on success; false on any GPU or structural error.
 */
template<typename Derived>
bool computeUncertainty(Eigen::MatrixXd & covarianceCameras, const Eigen::SparseMatrixBase<Derived> & jacobian, size_t countCameras, size_t countLandmarks)
{
    static_assert(Derived::IsRowMajor, "jacobian must be a row-major sparse matrix (RowMajor storage order)");

	magma_int_t err = magma_init();
	if (err)
    {
        ALICEVISION_LOG_ERROR("Error on magma_init: " << magma_strerror(err));
        return false;
    }

    magma_queue_t queue;
	magma_queue_create(0, &queue);

    utils::ScopeGuard guard([&queue]() {
        magma_queue_destroy(queue);
	    magma_finalize();
    });

    const Derived & J = jacobian.derived();
    const int n = J.cols();
        
    // Build the the squared column norms of J
    // We iterate per row as it is the storage of the matrix
    Eigen::VectorXd colSqNorms = Eigen::VectorXd::Zero(n);
    for (int row = 0; row < J.outerSize(); ++row)
    {
        for (typename Derived::InnerIterator it(J, row); it; ++it)
        {
            colSqNorms(it.col()) += it.value() * it.value();
        }
    }
    
    // Compute the scale, which is the inverse of the square root of colSqNorm
    Eigen::VectorXd invNorms = (colSqNorms.array() < 1e-24).select(Eigen::ArrayXd::Zero(n), colSqNorms.array().sqrt().inverse());

    int camBlocks = countCameras;
    int camParams = camBlocks * 6;
    int landmarkBlocks = countLandmarks;
    int landmarkParams = landmarkBlocks * 3;

    if (camParams + landmarkParams != n)
    {
        ALICEVISION_LOG_ERROR("Incorrect structure: camParams + landmarkParams != J.cols()");
        return false;
    }

    Eigen::MatrixXd Hcc;
    if (!computeHessianCameras(Hcc, invNorms, J, camBlocks, landmarkBlocks))
    {
        ALICEVISION_LOG_ERROR("Failed to build Hcc");
        return false;
    }

    Eigen::MatrixXd Hcc_inv;
    if (!computeHessianInverse(Hcc_inv, Hcc, queue))
    {
        ALICEVISION_LOG_ERROR("Failed to build inverse");
        return false;
    }
    
    // Cancel the scaling
    const Eigen::VectorXd invNorms_c = invNorms.head(camParams);
    covarianceCameras = invNorms_c.asDiagonal() * Hcc_inv * invNorms_c.asDiagonal();

    return true;
}

}
}