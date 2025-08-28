from setuptools import setup, find_packages

setup(
    name="mmsn",
    version="0.1.0",
    author="Shekhnaz Idrissova",
    author_email="shekhnaz2210@gmail.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "pandas",
        "numpy",
        "scikit-learn",
        "torch>=2.0",
        "torchvision",
        "torchaudio"
    ],
    extras_require={
        "pyg": [
            "torch-scatter",
            "torch-sparse",
            "torch-cluster",
            "torch-geometric",
        ]
    },
    zip_safe=False,
)

