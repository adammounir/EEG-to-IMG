# Same environment as `uv sync`, in a container. The PyTorch wheels bring their own CUDA,
# so a plain Python image is enough; the GPU comes from the NVIDIA container toolkit.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.21 /uv /uvx /usr/local/bin/

# Run as your host user, so files written to the repo (runs/, data/) are yours, not root's.
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} app \
 && useradd -m -u ${UID} -g ${GID} -s /bin/bash app \
 && mkdir -p /opt/venv /workspace \
 && chown app:app /opt/venv /workspace

USER app
# Mount points of the host folders shared in compose.yaml, created here so that they belong to `app`.
RUN mkdir -p /home/app/.neuralbench /home/app/.cache/huggingface /home/app/.cache/neuralset
# The virtual environment lives outside the repo: the repo is mounted over the image at run time.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /workspace

# Only the dependency files: the image is rebuilt only when they change, not when the code does.
COPY --chown=app:app pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=${UID},gid=${GID} \
    uv sync --frozen --all-groups

CMD ["bash"]
