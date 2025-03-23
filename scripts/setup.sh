#!/bin/bash

echo "🚀 Setting up the environment..."

# Create virtual environment if not exists
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "✅ Virtual environment created."
fi

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create necessary directories
mkdir -p data models logs tests notebooks

echo "✅ Environment setup complete!"
