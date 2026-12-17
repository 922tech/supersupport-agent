# Harness API image (Python FastAPI only — no Vite/Nest).
#
# Default base is azm-python-ci (reuse CI layers + venv as package cache):
#   make harness
# Standalone slim base:
#   make harness PYTHON_CI_IMAGE=python:3.13-slim-bookworm
# Registries (do not mix):
#   AZM_REGISTRY     our internal images (tag/push azm-harness; FROM azm-python-ci)
#   PYTHON_CI_IMAGE  pull base (azm CI image, optionally under AZM_REGISTRY)
#   PIP_INDEX_URL    pip package index (not a container registry)
#   make harness AZM_REGISTRY=registry.example.com/azm \
#     PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
#   make harness-push AZM_REGISTRY=ghcr.io/922tech/aihamkar-pkg  # buildx cache-from :latest + push
#
# Image tag: <latest-git-tag>-<short-commit> plus :latest.
# Labels: org.opencontainers.image.{created,revision,version} + git.* / azm.registry.

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

DOCKER          ?= docker
DOCKER_BUILDKIT ?= 1
export DOCKER_BUILDKIT

AZM_REGISTRY ?=
_AZM_REGISTRY := $(strip $(AZM_REGISTRY))
ifneq ($(_AZM_REGISTRY),)
_AZM_REGISTRY := $(patsubst %/,%,$(_AZM_REGISTRY))/
endif

GIT_TAG         ?= $(shell git describe --tags --abbrev=0 2>/dev/null || echo 0.0.0)
GIT_COMMIT      ?= $(shell git rev-parse --short HEAD)
GIT_COMMIT_FULL ?= $(shell git rev-parse HEAD)
BUILD_CREATED   ?= $(shell date -u +%Y-%m-%dT%H:%M:%SZ)
IMAGE_TAG       ?= $(GIT_TAG)-$(GIT_COMMIT)

HARNESS_IMAGE    ?= $(_AZM_REGISTRY)azm-harness
# Pull base for FROM — our CI image (under AZM_REGISTRY when set).
PYTHON_CI_IMAGE  ?= $(_AZM_REGISTRY)azm-python-ci
APT_MIRROR       ?= mirrors.aliyun.com
PIP_INDEX_URL    ?=

IMAGE_LABELS = \
	--label org.opencontainers.image.created=$(BUILD_CREATED) \
	--label org.opencontainers.image.revision=$(GIT_COMMIT_FULL) \
	--label org.opencontainers.image.version=$(GIT_TAG) \
	--label git.tag=$(GIT_TAG) \
	--label git.commit=$(GIT_COMMIT) \
	--label git.commit.full=$(GIT_COMMIT_FULL) \
	--label build.created=$(BUILD_CREATED) \
	--label azm.registry=$(_AZM_REGISTRY)

.PHONY: harness harness-push help

help:
	@echo "  harness        docker build $(HARNESS_IMAGE):$(IMAGE_TAG) (+ :latest) [AZM_REGISTRY]"
	@echo "  harness-push   buildx cache-from :latest + push (requires AZM_REGISTRY)"

harness:
	$(DOCKER) build -f deploy/Dockerfile.harness \
		--build-arg PYTHON_CI_IMAGE=$(PYTHON_CI_IMAGE) \
		--build-arg APT_MIRROR=$(APT_MIRROR) \
		--build-arg PIP_INDEX_URL=$(PIP_INDEX_URL) \
		--cache-from=$(PYTHON_CI_IMAGE) \
		$(IMAGE_LABELS) \
		-t $(HARNESS_IMAGE):$(IMAGE_TAG) \
		-t $(HARNESS_IMAGE):latest \
		$(ROOT)

# Registry buildx + push: reuse layers from previous azm-harness:latest (and CI base).
harness-push:
	@test -n "$(strip $(AZM_REGISTRY))" || (echo "AZM_REGISTRY is required for harness-push" >&2; exit 1)
	$(DOCKER) buildx build -f deploy/Dockerfile.harness \
		--build-arg PYTHON_CI_IMAGE=$(PYTHON_CI_IMAGE) \
		--build-arg APT_MIRROR=$(APT_MIRROR) \
		--build-arg PIP_INDEX_URL=$(PIP_INDEX_URL) \
		--cache-from type=registry,ref=$(HARNESS_IMAGE):latest \
		--cache-from type=registry,ref=$(PYTHON_CI_IMAGE):latest \
		$(IMAGE_LABELS) \
		-t $(HARNESS_IMAGE):$(IMAGE_TAG) \
		-t $(HARNESS_IMAGE):latest \
		--push \
		$(ROOT)
