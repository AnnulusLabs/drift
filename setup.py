from setuptools import find_packages, setup


setup(
    name="drift",
    version="0.1.0",
    description="Semantic diff tooling for meaning-level document changes.",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
    install_requires=["sentence-transformers>=2.7.0"],
)
