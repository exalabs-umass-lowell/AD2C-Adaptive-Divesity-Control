#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT

from setuptools import find_namespace_packages, setup

setup(
    name="adico",
    version="0.0.1",
    description="ADiCo: adaptive diversity control for cooperative MARL via extremum seeking control",
    url="https://github.com/Svar7769/adaptive-diversity-control",
    author="Svar Rajankumar Patel",
    author_email="svarrajankumar_patel@student.uml.edu",
    license="MIT",
    python_requires=">=3.10",
    # namespace discovery so the YAML-only conf/ folders are packaged without warnings
    packages=find_namespace_packages(include=["adico", "adico.*"]),
    package_data={"adico.conf": ["*.yaml", "**/*.yaml"]},
    install_requires=[
        "torch==2.10.0",
        "torchvision==0.25.0",
        "tensordict>=0.11,<0.12",
        "torchrl>=0.11,<0.12",
        "benchmarl==1.5.2",
        "vmas==1.5.2",
        "hydra-core>=1.3,<1.4",
        "numpy",
        "pyyaml",
        "matplotlib",
        "plotly",
        "wandb",
        "moviepy",
    ],
)
