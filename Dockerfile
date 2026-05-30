FROM python:3.11-slim

RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE ${STREAMLIT_SERVER_PORT:-8501}

CMD ["sh", "-c", "streamlit run app.py --server.port=${STREAMLIT_SERVER_PORT:-8501} --server.address=0.0.0.0"]