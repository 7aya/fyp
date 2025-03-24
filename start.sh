#!/bin/bash
export FLASK_APP=api.py
export FLASK_ENV=production
flask run --host=0.0.0.0 --port=10000

