from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="mmsn",
    version="0.1.0",
    author="Shekhnaz Idrissova",  # <- CHANGE THIS TO YOUR NAME
    author_email="shekhnaz2210@gmail.com",  # <- CHANGE THIS TO YOUR EMAIL
    description="Multi-Modal Sheaf Network for medical imaging",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/basiralab/MMSN",  # <- CHANGE yourusername TO YOUR GITHUB USERNAME
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "pre-commit>=2.0",
        ],
    },
)