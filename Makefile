# Harness API image (Python FastAPI only — no Vite/Nest).
#
# Default base is azm-python-ci (reuse CI layers + venv as package cache):
#   make harness
# Standalone slim base:
#   make harness PYTHON_CI_IMAGE=python:3.13-slim-bookworm
# Registry / mirrors:
#   make harness DOCKER_REGISTRY=registry.example.com/azm \
#     PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

DOCKER          ?= docker
DOCKER_BUILDKIT ?= 1
export DOCKER_BUILDKIT

DOCKER_REGISTRY ?=
_REGISTRY := $(strip $(DOCKER_REGISTRY))
ifneq ($(_REGISTRY),)
_REGISTRY := $(patsubst %/,%,$(_REGISTRY))/
endif

HARNESS_IMAGE    ?= $(_REGISTRY)azm-harness
PYTHON_CI_IMAGE  ?= $(_REGISTRY)azm-python-ci
APT_MIRROR       ?= mirrors.aliyun.com
PIP_INDEX_URL    ?=

.PHONY: harness help

help:
	@echo "  harness   docker build azm-harness FROM PYTHON_CI_IMAGE [DOCKER_REGISTRY/PIP_INDEX_URL]"

harness:
	$(DOCKER) build -f deploy/Dockerfile.harness \
		--build-arg PYTHON_CI_IMAGE=$(PYTHON_CI_IMAGE) \
		--build-arg APT_MIRROR=$(APT_MIRROR) \
		--build-arg PIP_INDEX_URL=$(PIP_INDEX_URL) \
		--cache-from=$(PYTHON_CI_IMAGE) \
		-t $(HARNESS_IMAGE) \
		$(ROOT)
