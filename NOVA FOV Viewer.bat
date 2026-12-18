@echo off
rem NOVA FOV Viewer: imports the newest machine models from the shared drive, then opens the viewer in the browser.
rem Settings (port, shared drive folder) are in settings.json next to this file.
rem Keep this window open while you use the viewer; closing it stops it.
title NOVA FOV Viewer
cd /d "%~dp0"
py serve.py %*
if errorlevel 1 pause
