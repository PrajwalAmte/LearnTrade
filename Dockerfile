FROM python:3.12-slim

# LightGBM needs libgomp1, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app

# The libraries first: they change less often than the code, so rebuilding is quicker.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY src/ src/
COPY markets/ markets/
RUN uv sync --frozen

EXPOSE 8787
CMD ["uv", "run", "--no-sync", "learntrade", "serve", "--host", "0.0.0.0", "--port", "8787"]
