# Clean Linux image for the app and its test suite (see the `test` profile in docker-compose.yml).
FROM python:3.12.16-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# Dependencies first, from pyproject.toml alone, so the layer caches across source edits.
# agentic-composite-memory comes from PyPI (the extra), not the sibling checkout.
ARG EXTRAS="mcp claude sessions-db postgres composite-memory dev"
COPY pyproject.toml ./
COPY docker/constraints.txt ./docker/constraints.txt
RUN python -c "import sys, tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + [d for e in sys.argv[1:] for d in p['optional-dependencies'][e]]))" \
    $EXTRAS > /tmp/requirements.txt \
 && pip install -c docker/constraints.txt -r /tmp/requirements.txt

# The package itself, editable like .venv-win; --no-deps: everything is installed above.
COPY README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps -c docker/constraints.txt -e .

COPY tests ./tests
COPY benchmarks ./benchmarks
COPY docker ./docker

CMD ["sh", "/app/docker/run-tests.sh"]
