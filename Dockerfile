FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN useradd --system --uid 10001 --create-home gym

EXPOSE 8000
ENV CHARCOT_GYM_MANIFEST=/usr/local/share/charcot-gym-manifest.json

FROM base AS ehr-web

ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 \
    && pip install --no-cache-dir '.[ehr-web]' \
    && playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/* \
    && env -u CHARCOT_GYM_MANIFEST charcot-gym manifest > "$CHARCOT_GYM_MANIFEST"

USER gym
CMD ["uvicorn", "charcot_gym.ehr_web.server:app", "--host", "0.0.0.0", "--port", "8000"]

FROM ehr-web AS openenv

USER root
RUN pip install --no-cache-dir '.[openenv,ehr-web-vm]' \
    && env -u CHARCOT_GYM_MANIFEST charcot-gym manifest > "$CHARCOT_GYM_MANIFEST"

USER gym
CMD ["uvicorn", "charcot_gym.openenv_adapter:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS default

RUN pip install --no-cache-dir '.[server]' \
    && env -u CHARCOT_GYM_MANIFEST charcot-gym manifest > "$CHARCOT_GYM_MANIFEST"

USER gym
CMD ["uvicorn", "charcot_gym.server:app", "--host", "0.0.0.0", "--port", "8000"]
