@echo off
title Object AI Vision Pro
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
set AUTO_OPEN_BROWSER=1
python app.py
pause
