import requests  # Used to make HTTP requests to the local LLM API

# Base URL of the local LLM chat API
base_url = "http://localhost:11434/api/chat"

# Timeout in seconds — prevents hanging forever if Ollama is slow or down
REQUEST_TIMEOUT = 60

def generate_response(prompt):
    """
    This function sends a prompt to the LLM and returns the generated response.
    """

    # Payload sent to the LLM API
    payload = {
        # Model name running locally
        "model": "phi3:latest",
        # "model": "llama3.2:1b",

        # Chat format input (required for /api/chat endpoint)
        # We send the user's prompt as a message
        "messages": [
            {
                "role": "user",        # Role defines who is sending the message
                "content": prompt      # Actual user query / prompt
            }
        ],

        # Model configuration parameters
        "options": {
            "temperature": 0.0,  # Controls randomness (lower = more deterministic)
            "num_ctx": 1024      # Maximum context window (token limit for input + output)
        },

        # Disable streaming → get full response at once (if stream=true it returns response as chunks)
        "stream": False
    }

    try:
        # Send POST request to the LLM API with the payload
        response = requests.post(base_url,json=payload,timeout=REQUEST_TIMEOUT)
            # Check if API call failed
        if response.status_code != 200:
            # Return error message if something went wrong
            return f"Error: LLM returned status {response.status_code} - {response.text}"
            # Extract and return only the model's generated reply
        return response.json()["message"]["content"]
    
    except requests.exceptions.Timeout:
        return "Error: LLM took too long to repsond. Please try again."
    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to Ollama. Please make sure it is running in the localhost:11434"
    except Exception as e: 
        return f"Error: Unexpected issue"
