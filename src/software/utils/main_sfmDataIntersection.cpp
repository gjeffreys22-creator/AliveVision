// This file is part of the AliceVision project.
// Copyright (c) 2024 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#include <aliceVision/sfmData/SfMData.hpp>
#include <aliceVision/sfmDataIO/sfmDataIO.hpp>
#include <aliceVision/cmdline/cmdline.hpp>
#include <aliceVision/system/main.hpp>
#include <boost/program_options.hpp>

#include <string>
#include <set>

// These constants define the current software version.
// They must be updated when the command line is changed.
#define ALICEVISION_SOFTWARE_VERSION_MAJOR 1
#define ALICEVISION_SOFTWARE_VERSION_MINOR 0

using namespace aliceVision;

namespace po = boost::program_options;

int aliceVision_main(int argc, char** argv)
{
    // command-line parameters
    std::string sfmDataFilename1;
    std::string sfmDataFilename2;
    std::string outSfMDataFilename;

    // clang-format off
    po::options_description requiredParams("Required parameters");
    requiredParams.add_options()
        ("input1,i", po::value<std::string>(&sfmDataFilename1)->required(),
         "Path to the first SfMData file.")
        ("input2,j", po::value<std::string>(&sfmDataFilename2)->required(),
         "Path to the second SfMData file.")
        ("output,o", po::value<std::string>(&outSfMDataFilename)->required(),
         "Output SfMData scene.");
    // clang-format on

    CmdLine cmdline("AliceVision sfmDataIntersection");
    cmdline.add(requiredParams);
    if (!cmdline.execute(argc, argv))
    {
        return EXIT_FAILURE;
    }

    // Load input scenes
    sfmData::SfMData sfmData1;
    if (!sfmDataIO::load(sfmData1, sfmDataFilename1, sfmDataIO::ESfMData::ALL))
    {
        ALICEVISION_LOG_ERROR("The input SfMData file '" << sfmDataFilename1 << "' cannot be read");
        return EXIT_FAILURE;
    }

    sfmData::SfMData sfmData2;
    if (!sfmDataIO::load(sfmData2, sfmDataFilename2, sfmDataIO::ESfMData::ALL))
    {
        ALICEVISION_LOG_ERROR("The input SfMData file '" << sfmDataFilename2 << "' cannot be read");
        return EXIT_FAILURE;
    }

    // Build sets of view IDs for each SfMData
    std::set<IndexT> viewsSet1;
    for (const auto& [viewId, _] : sfmData1.getViews())
    {
        viewsSet1.insert(viewId);
    }

    std::set<IndexT> viewsSet2;
    for (const auto& [viewId, _] : sfmData2.getViews())
    {
        viewsSet2.insert(viewId);
    }

    ALICEVISION_LOG_INFO("SfMData1: " << sfmData1.getViews().size() << " views, "
                                      << sfmData1.getLandmarks().size() << " landmarks");
    ALICEVISION_LOG_INFO("SfMData2: " << sfmData2.getViews().size() << " views, "
                                      << sfmData2.getLandmarks().size() << " landmarks");

    // Start the output from sfmData1 and merge the cameras from sfmData2 into it
    sfmData::SfMData outputSfmData = sfmData1;

    {
        auto& views = outputSfmData.getViews();
        views.insert(sfmData2.getViews().begin(), sfmData2.getViews().end());
    }
    {
        auto& intrinsics = outputSfmData.getIntrinsics();
        intrinsics.insert(sfmData2.getIntrinsics().begin(), sfmData2.getIntrinsics().end());
    }
    {
        auto& poses = outputSfmData.getPoses();
        poses.insert(sfmData2.getPoses().begin(), sfmData2.getPoses().end());
    }
    {
        auto& rigs = outputSfmData.getRigs();
        rigs.insert(sfmData2.getRigs().begin(), sfmData2.getRigs().end());
    }

    outputSfmData.addFeaturesFolders(sfmData2.getRelativeFeaturesFolders());
    outputSfmData.addMatchesFolders(sfmData2.getRelativeMatchesFolders());

    // Merge landmarks from sfmData2, keeping existing ones in case of ID conflict
    {
        auto& landmarks = outputSfmData.getLandmarks();
        for (const auto& [landmarkId, landmark] : sfmData2.getLandmarks())
        {
            if (landmarks.find(landmarkId) == landmarks.end())
            {
                landmarks.emplace(landmarkId, landmark);
            }
        }
    }

    ALICEVISION_LOG_INFO("Total landmarks before filtering: " << outputSfmData.getLandmarks().size());

    // Filter landmarks: keep only those with observations from BOTH sets of cameras
    auto& landmarks = outputSfmData.getLandmarks();
    for (auto it = landmarks.begin(); it != landmarks.end();)
    {
        bool hasObsFromSet1 = false;
        bool hasObsFromSet2 = false;

        for (const auto& [viewId, obs] : it->second.getObservations())
        {
            if (viewsSet1.count(viewId))
            {
                hasObsFromSet1 = true;
            }
            if (viewsSet2.count(viewId))
            {
                hasObsFromSet2 = true;
            }

            if (hasObsFromSet1 && hasObsFromSet2)
            {
                break;
            }
        }

        if (hasObsFromSet1 && hasObsFromSet2)
        {
            ++it;
        }
        else
        {
            it = landmarks.erase(it);
        }
    }

    ALICEVISION_LOG_INFO("Total landmarks after filtering: " << outputSfmData.getLandmarks().size());

    if (!sfmDataIO::save(outputSfmData, outSfMDataFilename, sfmDataIO::ESfMData::ALL))
    {
        ALICEVISION_LOG_ERROR("An error occurred while trying to save '" << outSfMDataFilename << "'");
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
