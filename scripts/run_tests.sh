#!/bin/bash

echo "🚀 Running all tests..."
pytest tests/ --disable-warnings --maxfail=1 -q

echo "✅ Tests completed!"
