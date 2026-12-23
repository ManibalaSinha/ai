FROM python:3.12-slim#Defines the base Docker image. | First instruction in every Dockerfile. | Starts from Debian’s slim Python 3.12 environment, providing Python and basic OS tools while keeping the image smaller than a full Debian image.

ENV PYTHONDONTWRITEBYTECODE=1 \#Starts a block of container environment variables. | Container runtime environment.
    PYTHONUNBUFFERED=1 \#Disables Python’s output buffering. | Container runtime environment. | Application logs appear in the container log immediately, which makes startup and runtime logs easier to inspect.
    CHROMA_DB_PATH=/data/chroma_db \#Sets the ChromaDB storage directory. | Runtime environment variable. | The application can read this variable and persist the vector database under `/data/chroma_db`. 
    UPLOAD_FOLDER=/data/uploaded_docs#Sets the uploaded-document directory. | Runtime environment variable. | Uploaded files are stored persistently under `/data/uploaded_docs` instead of in the application directory

WORKDIR /app#Changes the default working directory inside the image. | Container filesystem. | Future `COPY`, `RUN`, and `CMD` instructions execute relative to `/app`.

COPY requirements.txt .#Copies `requirements.txt` from the repository into `/app/requirements.txt`. | Build context → `/app` in the image. | Separating dependency copying from application copying allows Docker to reuse the dependency cache when application code changes. 
RUN pip install --no-cache-dir -r requirements.txt#Installs the Python dependencies. | During `docker build`. | `--no-cache-dir` prevents pip from retaining downloaded package caches, reducing the final image size.

COPY app ./app#Copies the repository’s `app` directory into `/app/app`. | Build context → container. | Makes modules such as `app.main`, `app.services`, and `app.routes` available to Uvicorn.

EXPOSE 8000#Documents that the application listens on port `8000`. | Docker image metadata. | It does not open a host port by itself; it informs Docker and users that port `8000` is the service port.

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \#Starts a container health check. | Docker container runtime. | Runs every 30 seconds, allows five seconds per check, waits 60 seconds before normal health failures count, and requires three consecutive failures to mark the container unhealthy.
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/').read()"#Defines the health-check command. | Executed inside the container. | Python requests the FastAPI root endpoint at `/`; success means the API is reachable. Any HTTP or network failure marks that health check as failed.

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]#Defines the process started when the container runs. | Container startup. | Starts Uvicorn using the FastAPI application exported from `app.main:app`, listens on all container network interfaces, and exposes the API through port `8000`.
