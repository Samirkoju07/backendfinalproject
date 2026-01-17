# Use an official Python runtime as a parent image
FROM python:3.12-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements.txt file into the container at /app
COPY ./requirements.txt /app/requirements.txt

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy all contents from the backend folder into /app in the container
# (Assuming main.py and other code are directly in ./backend)
COPY . /app

# Make port 80 available to the world outside this container
EXPOSE 80

# Run uvicorn with the FastAPI app
# Assuming your app instance is named 'app' in main.py directly at the root of your backend code
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]