from setuptools import setup, find_packages

setup(
    name="neuromesh",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "PyYAML>=6.0",
        "Pillow>=9.0.0",
        "matplotlib>=3.7.0",
        "tqdm>=4.65.0",
    ],
)
