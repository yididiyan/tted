from setuptools import setup

NAME = 'vbgcp'
DESCRIPTION = 'Probabilistic Time-aligned Tensor Decomposition for Spike Count Data'
AUTHOR = 'Yididiya Nadew, Hugo Soulat'
EMAIL = 'yididiya@iastate.edu'
VERSION = "0.1"
URL = 'https://github.com/yididiyan/tted'
LICENSE = 'MIT'

install_requires = [
    'numpy',
    'scipy',
    'munkres',
]

setup(
    name=NAME,
    version=VERSION,
    packages=['vbgcp'],
    description=DESCRIPTION,
    url=URL,
    author=AUTHOR,
    author_email=EMAIL,
    license=LICENSE,
    install_requires=install_requires,
    python_requires='>=3.7',
)