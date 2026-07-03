# Pinned tool image for byte-identical metric measurement across all snapshots
# of all repos. The analyzed repo's own configs can never influence results
# because the source is mounted read-only and tools are pointed at our fixed
# configs explicitly.
#
#   Pull:   podman pull ghcr.io/lukaswestholt/mining-tools@sha256:d92700d6511bf9c7060ec3b2c787f889e8fd4c324cc19fe7930a1e863eb87464
#   Build:  docker build -t mining-tools:3 docker/
#   Run:    docker run --rm --network=none -v <worktree>:/src:ro mining-tools:3 "<cmd>"
#
# The image tag (mining-tools:3) is part of the measurement cache key — bump it
# whenever any pinned tool version below changes, so stale measurements are not
# reused. (v3 adds jscpd for the code-duplication metric.)
# Base pinned by digest (amd64 manifest)
FROM python:3.11-slim@sha256:a01e48f10f90ac3ee65ef6937b9d7c831a3570c81b98d39a547ff09fb359de7f

# System tools: perl (runs cloc), git, curl (setup only).
RUN apt-get update && apt-get install -y --no-install-recommends \
        perl git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# cloc — single-file Perl script, pinned by release tag.
RUN curl -fsSL https://github.com/AlDanial/cloc/releases/download/v2.06/cloc-2.06.pl \
        -o /usr/local/bin/cloc \
    && chmod +x /usr/local/bin/cloc

# Node 20 LTS for ESLint.
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Python metric tools (pinned). lizard/radon are also pinned in the app's
# uv.lock and normally run in-process; they live here too so the image is a
# complete, self-contained measurement toolbox.
RUN pip install --no-cache-dir "ruff==0.15.12" "lizard==1.22.1" "radon==6.0.1"

# ESLint installed as an isolated local project so flat-config plugin
# resolution is deterministic regardless of the mounted source tree.
WORKDIR /opt/eslint
COPY eslint/package.json /opt/eslint/package.json
RUN npm install --no-audit --no-fund
COPY eslint/eslint.config.mjs /opt/eslint/eslint.config.mjs

# Fixed, project-independent ruff ruleset.
COPY ruff.toml /config/ruff.toml

# jscpd — token-based copy/paste detector for the code-duplication metric.
# Isolated local project so its version/resolution is deterministic.
WORKDIR /opt/jscpd
RUN npm install --no-audit --no-fund jscpd@4.0.5
ENV PATH="/opt/jscpd/node_modules/.bin:${PATH}"

WORKDIR /src
ENTRYPOINT ["/bin/sh", "-c"]
