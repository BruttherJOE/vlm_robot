from ollama import Client # <--- Import the Client class
from ollama import ChatResponse
import os
import sys
import time

# --- Configuration ---
OLLAMA_HOST_URL = 'http://10.1.100.100:11434' # <--- IMPORTANT: Change this to your server's IP address
OLLAMA_MODEL = 'qwen2.5vl:7b'
IMAGE_FILE_PATH = "./temp/wood.jpg" 


VLM_PROMPT = (
    "You are a humanoid robot using a head-mounted camera. Analyze the short video segment carefully.\n"
    "Your goal is to act conservatively and safely, like a cautious human navigator.\n\n"
    "Strict definitions and decision rules:\n"
    "- wall_detected = true ONLY if a solid wall, closed door, or large obstacle is "
    "VERY close directly ahead (less than ~1 meter) and clearly blocks forward movement.\n"
    "  * If open space or a visible corridor exists to the left or right, still mark wall_detected=true "
    "    but describe the available direction (e.g., 'wall ahead, corridor right').\n"
    "  * If there is still comfortable space to move forward, or the wall is distant, set wall_detected=false.\n"
    "  * Example true cases: standing directly in front of a blank wall or closed door.\n"
    "  * Example false cases: hallway continues, wall far ahead, partial obstacle only.\n\n"
    "- entrance_detected = true ONLY if a MAIN ENTRANCE with a GLASS DOOR is clearly visible ahead.\n"
    "  * The door must appear transparent or reflective, often showing interior lights or printed text.\n"
    "  * Handles or frames should be centered and close, indicating stopping distance (~1 meter or less).\n"
    "  * If the glass door is far away or partially visible, set entrance_detected=false.\n"
    "  * Example true: fully visible glass entrance door with text or reflection, near distance.\n"
    "  * Example false: solid wall, opaque door, or far reflective surface.\n\n"
    " * If the Glass doors is very very close (less than 1 meter), set entrance_detected=true. Should Stop immediately. if there is still space to move forward, set entrance_detected=false."
    "- description: A concise factual observation (<=12 words)."
    "- If uncertain about any condition, set both booleans to false.\n"
    "return JSON ONLY with:\n"
    "{"
    "\"description\": string (<=50 words), "
    "\"wall_detected\": bool, "
    "\"entrance_detected\": bool, "
    "\"obstacle_direction\": string (one of ['front','left','right','none']), "
    "\"suggested_action\": string (one of ['forward','turn_left','turn_right','stop'])"
    "}.\n\n"
    "Rules:\n"
    "- wall_detected = true ONLY if a solid wall/obstacle is very close (~1 m).\n"
    "- entrance_detected = true ONLY if a main reflective glass door is very close (<1 m).\n"
    "- obstacle_direction: 'front','left','right','none'.\n"
    "- suggested_action: forward / turn_left / turn_right / stop.\n"
    "- Valid JSON output only."
    
)



# --- Setup Client ---
try:
    # Initialize the client with the remote host URL
    client = Client(host=OLLAMA_HOST_URL)
except Exception as e:
    print(f"Error initializing Ollama client: {e}", file=sys.stderr)
    print(f"Check if the URL '{OLLAMA_HOST_URL}' is correct and accessible.", file=sys.stderr)
    sys.exit(1)


# --- Input Validation (Recommended) ---
if not os.path.exists(IMAGE_FILE_PATH):
    print(f"Error: Image file not found at '{IMAGE_FILE_PATH}'. Please update the path.")
    sys.exit(1)

# --- Multimodal Chat ---
print(f"--- Analyzing image {IMAGE_FILE_PATH} with model {OLLAMA_MODEL} on {OLLAMA_HOST_URL} ---")

try:
    t0 = time.perf_counter()

    # Use the client object to call the chat method
    response: ChatResponse = client.chat(model=OLLAMA_MODEL, messages=[
      {
        'role': 'user',
        'content': VLM_PROMPT,
        'images': [IMAGE_FILE_PATH], 
      },
    ])

    # Access and print the response content
    print("\n--- Response Content ---")
    print(response['message']['content'])
    print("------------------------")
    elapsed = time.perf_counter() - t0
    print(f"\nTime taken: {elapsed:.2f} seconds")

except Exception as e:
    print(f"\nFailed to get response from Ollama server: {e}", file=sys.stderr)
    print("Ensure the server is running, the model is pulled, and there are no firewall issues.", file=sys.stderr)