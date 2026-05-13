FROM python:3.10-slim-bullseye 
WORKDIR /app 
COPY app.py . 
COPY model.h5 . 
RUN pip install --no-cache-dir flask pillow numpy tensorflow-cpu 
CMD ["python", "app.py"] 
EXPOSE 5000 
