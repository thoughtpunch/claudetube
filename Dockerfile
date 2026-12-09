# faster-whisper requires ONNX Runtime, which ships wheels through Python 3.14.
FROM python:3.14-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

RUN useradd --create-home claudetube
ENV PATH="/home/claudetube/.local/bin:${PATH}"
USER claudetube
WORKDIR /home/claudetube/app

COPY --chown=claudetube:claudetube . .

RUN pip install --no-cache-dir ".[mcp]"

# Cache directory for downloaded videos
RUN mkdir -p /home/claudetube/.claudetube
VOLUME ["/home/claudetube/.claudetube"]

ENTRYPOINT ["claudetube-mcp"]
