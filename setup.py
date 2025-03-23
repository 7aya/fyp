from setuptools import setup, find_packages

setup(
    name="financial_anomaly_detection",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "tensorflow",
        "shap",
        "lime",
        "matplotlib",
        "seaborn",
        "flask",
        "pyyaml",
        "pytest",
        "streamlit",  # For visualization
        "gunicorn"  # For production API
    ],
    entry_points={
        'console_scripts': [
            'run-system = main:main',  # Run the system from main.py
        ]
    },
)
