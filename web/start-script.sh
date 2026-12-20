#!/bin/sh
# starts the app in the Docker image (SciLifeLab Serve asks for a start script in the working folder).
# VTK draws on a virtual screen: through EGL alone, PyVista replaces yabplot's FXAA with SSAA, which takes
# twice the time and up to 1 GB more. Xvfb is started here, as xvfb-run as the first process waits forever
# a restarted container still has the lock of the last Xvfb, which would stop this one
rm -f /tmp/.X99-lock
Xvfb :99 -screen 0 1920x1080x24 -nolisten tcp &
export DISPLAY=:99
# /home/data: where the storage of the project is connected on Serve. without it only the last 24 hours are counted
exec python web/app.py --online --counts /home/data --host 0.0.0.0 --port 8000 --no-browser
