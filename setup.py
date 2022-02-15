import imp
from setuptools import setup, find_packages

pkg = "bluebrain_models"

VERSION = imp.load_source("", f"{pkg}/version.py").__version__

with open('README.rst', encoding='utf-8') as f:
    README = f.read()

setup(
    name=pkg.replace("_", "-"),
    author="Hugo Dictus",
    version=VERSION,
    long_description=README,
    long_description_content_type="text/x-rst",
    description="bluebrain-specific model code for analysis-library",
    license="BBP-internal-confidential",
    python_requires='>=3.8',
    packages=find_packages(),
    classifiers=[
        'Development Status :: Pre-Alpha',
        'Programming Language :: Python',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
    ],
)
