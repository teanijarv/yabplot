# The web app for a server without a graphics card, with the limits of --online and the atlases inside the image.
# Build from the root of the repo:  docker build -f web/Dockerfile -t yabplot-web .
# Run:                              docker run -p 8000:8000 yabplot-web   (then open http://localhost:8000)
FROM python:3.11-slim

# OpenGL without a screen or graphics card: VTK draws with Mesa in software, on a virtual screen (Xvfb, see start-script.sh)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 xvfb \
    && rm -rf /var/lib/apt/lists/* && mkdir -m 1777 /tmp/.X11-unix
COPY --from=ghcr.io/astral-sh/uv:0.8.16 /uv /usr/local/bin/uv

# hosts such as SciLifeLab Serve run the container as user 1000
RUN useradd --create-home --uid 1000 yabplot
USER yabplot
WORKDIR /home/yabplot/app
ENV UV_PROJECT_ENVIRONMENT=/home/yabplot/venv UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    PATH=/home/yabplot/venv/bin:$PATH PYTHONUNBUFFERED=1

# the libraries first, so that a change in the code does not install them again
COPY --chown=yabplot web/pyproject.toml web/uv.lock web/
RUN uv sync --project web --frozen --no-dev --no-install-package yabplot
COPY --chown=yabplot pyproject.toml README.md LICENSE MANIFEST.in ./
COPY --chown=yabplot yabplot yabplot
RUN uv sync --project web --frozen --no-dev

# the atlases and the data of the examples, so that they are not downloaded again after every restart
COPY --chown=yabplot web/atlases.py web/atlases.json web/samples.py web/
RUN python web/atlases.py download && python web/samples.py download

COPY --chown=yabplot docs/assets/yabplot_logo.png docs/assets/favicon.svg docs/assets/
COPY --chown=yabplot web web
COPY --chown=yabplot --chmod=755 web/start-script.sh ./
EXPOSE 8000
CMD ["./start-script.sh"]
