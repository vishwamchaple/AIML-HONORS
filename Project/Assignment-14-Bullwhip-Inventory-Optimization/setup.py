from setuptools import setup, find_packages

setup(
    name="supplychain-inventory-audit",
    version="1.0.0",
    description="Multi-echelon supply-chain simulation and inventory audit package",
    package_dir={"": "src"},
    packages=find_packages("src"),
    python_requires=">=3.10",
    install_requires=["numpy", "pandas"],
)
