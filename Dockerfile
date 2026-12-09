# Environment for the artifact of "Not yet ready for prime time: LLMs struggle to answer IoT privacy
# questions" (PoPETs 2027). Build:  docker build -t iotqa .
# Run all analyses:  docker run --rm -v "$PWD/outputs:/artifact/outputs" iotqa ./reproduce.sh

# Python 3.12.6 on Debian 12, pinned by digest (amd64 and arm64).
FROM python:3.12.6-slim-bookworm@sha256:ad48727987b259854d52241fac3bc633574364867b8e20aec305e6e7f4028b26

# Chromium: used by Kaleido to write the figures as PDF and PNG files.
RUN apt-get update \
    && apt-get install -y --no-install-recommends chromium \
    && rm -rf /var/lib/apt/lists/*
ENV BROWSER_PATH=/usr/bin/chromium

# uv installs the exact package versions in uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /artifact
COPY pyproject.toml uv.lock .python-version README.md LICENSE ./
RUN uv sync --frozen --no-install-project --extra notebook
COPY . .
RUN uv sync --frozen --extra notebook
ENV PATH=/opt/venv/bin:$PATH

EXPOSE 8888
CMD ["bash"]
