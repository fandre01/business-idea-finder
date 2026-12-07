# Recipe to run the app on a server (used by Hugging Face Spaces).
FROM python:3.12-slim

# Hugging Face runs the app as user number 1000. I make that user, so the app never
# runs as the all-powerful "root" user (safer).
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /home/user/app

# Install the packages first (Docker keeps this step in memory, so rebuilds are fast)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then copy the app
COPY --chown=user . .

# Hugging Face expects the app on port 7860
EXPOSE 7860
CMD ["shiny", "run", "app.py", "--host", "0.0.0.0", "--port", "7860"]
