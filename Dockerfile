# Dockerfile - ONE image for the whole project (pipeline + app).
#
# Why Docker? "It works on my computer" is not enough. The image has the same Python and the
# same package versions everywhere: my laptop, my teacher's laptop, or a cloud server.
#
# Build:  docker build -t business-finder .
# Use it with docker-compose.yml (it runs the pipeline first, then the app).

FROM python:3.12-slim

WORKDIR /project

# 1. Install the packages FIRST. Docker saves this step ("layer cache"), so when only my code
#    changes, the rebuild skips this slow step.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Then copy the code (the data is NOT copied: it comes in as a "volume", see docker-compose.yml)
COPY src/ src/
COPY app/ app/
COPY tests/ tests/
COPY pytest.ini .

# Prefect runs without its server inside the container (a temporary local one is used)
ENV PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["shiny", "run", "app/app.py", "--host", "0.0.0.0", "--port", "8000"]
