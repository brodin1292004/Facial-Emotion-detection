@echo off
echo Starting MindSense server...
python -m pip install flask flask-cors --quiet
python app.py
