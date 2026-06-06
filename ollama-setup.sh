#!/bin/bash

# Start Ollama in the background
/bin/ollama serve &

# Wait for Ollama to start
echo "Waiting for Ollama to start..."
while ! (echo > /dev/tcp/localhost/11434) >/dev/null 2>&1; do
    sleep 2
done

echo "Ollama is up. Pulling specific model tag: mistral-nemo:12b-instruct-2407-q5_K_M..."
ollama pull mistral-nemo:12b-instruct-2407-q5_K_M

echo "Creating custom model hdms-mistral from Modelfile..."
ollama create hdms-mistral -f /Modelfile

echo "Model creation complete."
# Wait for background process
wait
