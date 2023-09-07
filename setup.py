import imp
from setuptools import setup, find_packages


VERSION = imp.load_source("", "bluebrain_models/version.py").VERSION

with open('README.rst', encoding='utf-8') as f:
    README = f.read()

setup(
    name='bluebrain-models',
    author="bbp",
    version=VERSION,
    long_description=README,
    long_description_content_type="text/x-rst",
    description="bluebrain-specific model code for analysis-library",
    license="BBP-internal-confidential",
    python_requires='>=3.8',
    packages=find_packages(),
    url="https://bbpteam.epfl.ch/documentation/projects/bluebrain-models/latest/index.html",
    project_urls={
        "Tracker": "https://bbpteam.epfl.ch/project/issues/browse/MMBVISCX-19",
        "Source": "https://bbpgitlab.epfl.ch/circuits/personal/bluebrain-models",
    },
    install_requires=[
        'numpy',
        'pandas',
        'seaborn',
        'bluepysnap @ git+https://github.com/BlueBrain/snap.git@nsetm-2186',
        'analysis-neuro',
        'numpy-quaternion',
        'voxcell',
        'lazy',
        'blueetl[all]==0.1.2',
        'visual-cortex-analysis',
        'pytest-xdist',
    ],

    classifiers=[
        'Development Status :: Pre-Alpha',
        'Programming Language :: Python',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
    ],
)
