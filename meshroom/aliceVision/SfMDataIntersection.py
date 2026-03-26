__version__ = "1.0"

from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL


class SfMDataIntersection(desc.AVCommandLineNode):
    commandLine = "aliceVision_sfmDataIntersection {allParams}"
    size = desc.DynamicNodeSize("input1")

    category = "Utils"
    documentation = """
Filters the 3D landmarks of two SfMData files to keep only the ones that have
observations from both sets of cameras (one set per input SfMData).

The output SfMData contains all cameras from both inputs, but only the landmarks
that are observed by at least one camera from each input.

This is typically used after a merge (e.g. SfMMerge) to extract the landmarks
that are shared between two independently reconstructed camera groups.
"""

    inputs = [
        desc.File(
            name="input1",
            label="Input SfMData 1",
            description="First SfMData file.",
            value="",
        ),
        desc.File(
            name="input2",
            label="Input SfMData 2",
            description="Second SfMData file.",
            value="",
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug, trace).",
            values=VERBOSE_LEVEL,
            value="info",
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="SfMData",
            description="Path to the output SfMData file containing the intersection landmarks.",
            value="{nodeCacheFolder}/sfmData.abc",
        ),
    ]
