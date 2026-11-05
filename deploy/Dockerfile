# SuperSupport all-in-one: Vite frontend + Nest API + Python harness.
# Backups are NOT copied into the image — mount deploy/backups at runtime.

# ---- frontend ----
FROM node:22-bookworm-slim AS web-build
WORKDIR /web
COPY app/web/package.json app/web/package-lock.json ./
RUN npm ci
COPY app/web/ ./
RUN npm run build

# ---- nest ----
FROM node:22-bookworm-slim AS nest-build
WORKDIR /api
COPY app/api/package.json app/api/package-lock.json ./
RUN npm ci
COPY app/api/ ./
RUN npx prisma generate && npm run build \
  && npm prune --omit=dev

# ---- runtime ----
FROM node:22-bookworm-slim AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MEM0_TELEMETRY=false

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 \
      python3-pip \
      python3-venv \
      nginx \
      curl \
      ca-certificates \
      gnupg \
      tini \
    && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
      | gpg --dearmor -o /usr/share/keyrings/pgdg.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/pgdg.gpg] http://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
      > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-client-17 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Harness source then venv (dockerignore excludes local .venv)
COPY agent/pyproject.toml agent/README.md /app/agent/
COPY agent/ /app/agent/
RUN python3 -m venv /app/agent/.venv \
  && /app/agent/.venv/bin/pip install --upgrade pip \
  && /app/agent/.venv/bin/pip install /app/agent \
  && rm -rf /app/agent/bin \
  && rm -rf /root/.cache/pip

# Nest (built)
COPY --from=nest-build /api/dist /app/api/dist
COPY --from=nest-build /api/node_modules /app/api/node_modules
COPY --from=nest-build /api/package.json /app/api/package.json
COPY --from=nest-build /api/prisma /app/api/prisma
COPY --from=nest-build /api/prisma.config.ts /app/api/prisma.config.ts
COPY --from=nest-build /api/generated /app/api/generated

# Frontend static
COPY --from=web-build /web/dist /app/web/dist
COPY deploy/nginx.conf /etc/nginx/sites-available/default
RUN rm -f /etc/nginx/sites-enabled/default \
  && ln -s /etc/nginx/sites-available/default /etc/nginx/sites-enabled/default

# Deploy scripts only (no backup payloads)
COPY deploy/scripts /app/deploy/scripts
COPY deploy/entrypoint.sh /app/deploy/entrypoint.sh
RUN chmod +x /app/deploy/scripts/*.sh /app/deploy/entrypoint.sh

ENV SESSION_DATA_DIR=/data/sessions \
    PORT=3002 \
    HARNESS_HTTP_URL=http://127.0.0.1:8000

EXPOSE 80 3002 8000
VOLUME ["/data/sessions", "/backups"]

ENTRYPOINT ["/usr/bin/tini", "--", "/app/deploy/entrypoint.sh"]
