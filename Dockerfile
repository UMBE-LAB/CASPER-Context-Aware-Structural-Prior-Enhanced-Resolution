# CPU environment for the tests and the quick-start example. For GPU training, see docs/installation.md.
FROM python:3.12.3-slim

WORKDIR /casper
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-dev.txt

COPY . .

CMD ["python", "-m", "pytest", "-q"]
