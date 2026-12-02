# Recipe to run the app on a server (used by Hugging Face Spaces).
FROM python:3.12-slim
WORKDIR /app

# Install the packages first (Docker keeps this step in memory, so rebuilds are fast)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then copy the app
COPY . .

# Hugging Face expects the app on port 7860
EXPOSE 7860
CMD ["shiny", "run", "app.py", "--host", "0.0.0.0", "--port", "7860"]
