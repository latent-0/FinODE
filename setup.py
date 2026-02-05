"""
FINODE Setup Configuration
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="finode",
    version="1.0.0",
    author="AI Systems Team",
    description="Financial Intelligence via Neural ODEs - Agentic AI System",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.10",
    install_requires=[
        "groq>=0.4.0",
        "pydantic>=2.0.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "sentence-transformers>=2.2.0",
        "transformers>=4.30.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "cryptography>=41.0.0",
        "pandas>=2.0.0",
        "python-dotenv>=1.0.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "faiss": ["faiss-cpu>=1.7.0"],
        "milvus": ["milvus>=2.3.0"],
        "torch": ["torch>=2.0.0"],
    },
    entry_points={
        "console_scripts": [
            "finode-demo=finode.demo.run_query:run_demo",
            "finode-server=finode.api.server:main",
        ],
    },
)
