# Whisper Live

Real-time streaming transcription using `faster-whisper` and WebSockets.

## Features

- **Live Transcription**: Streams partial and final transcription results back to the client.
- **GPU Accelerated**: Uses `faster-whisper` with CUDA support for low-latency inference.
- **VAD Integration**: Uses Silero VAD to filter out silence and improve performance.
- **WebSocket Interface**: Simple binary protocol for audio streaming and JSON for results.

## Architecture

The system follows a producer-consumer pattern:
1. **Client** sends raw 16-bit PCM audio chunks via WebSocket.
2. **Server** buffers the audio and runs a continuous transcription loop.
3. **VAD** identifies speech segments to avoid transcribing silence.
4. **Faster-Whisper** performs inference on the audio buffer.
5. **Results** (partial and final) are sent back to the client as JSON.

## Setup

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (recommended)
- `uv` installed (`pip install uv`)

### Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd whisper-live
   ```

2. Create a virtual environment and install dependencies using `uv`:
   ```bash
   uv venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   uv pip install -e .
   ```

3. (Optional) Install development dependencies:
   ```bash
   uv pip install -e ".[dev]"
   ```

### Configuration

Edit `config.yaml` to customize the server, model, and audio settings.
If you have a local model, set `model_path` in `config.yaml`.

## Running the Server

```bash
python -m whisper_live.server
```

The server will start on `http://0.0.0.0:8000` by default.

## WebSocket Protocol

### Client -> Server

- **Binary**: Send raw 16-bit PCM audio chunks (16kHz, mono).
- **Text**: Send JSON for control (optional).

### Server -> Client

- **JSON**:
  ```json
  {
    "text": "transcribed text",
    "start": 0.0,
    "end": 1.5,
    "completed": false
  }
  ```

## Development

### Running Tests

```bash
pytest
```

### Linting and Formatting

```bash
black .
ruff check .
```
