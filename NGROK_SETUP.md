# Setting Up ngrok for Federated Learning

This guide explains how to connect 2 client computers to your laptop (server) using ngrok.

## Prerequisites

1. **Install pyngrok** (if not already installed):

   ```bash
   pip install pyngrok
   ```

2. **Get ngrok authtoken** (free account):
   - Sign up at https://dashboard.ngrok.com/signup
   - Go to https://dashboard.ngrok.com/get-started/your-authtoken
   - Copy your authtoken

## Step-by-Step Instructions

### On Your Laptop (Server):

1. **Set your ngrok authtoken** (choose one method):

   **Option A: Environment Variable (Recommended)**

   ```bash
   export NGROK_AUTHTOKEN="your_authtoken_here"
   ```

   **Option B: Command Line Argument**

   ```bash
   python server.py --use-ngrok --ngrok-token "your_authtoken_here"
   ```

   **Option C: Set it permanently in your shell profile**

   ```bash
   echo 'export NGROK_AUTHTOKEN="your_authtoken_here"' >> ~/.zshrc
   source ~/.zshrc
   ```

2. **Start the server with ngrok:**

   ```bash
   python server.py --use-ngrok --port 8080
   ```

3. **Copy the ngrok TCP address** that appears in the output. It will look like:
   ```
   TCP Address: 0.tcp.ngrok.io:12345
   ```
   Or the full URL:
   ```
   Public URL: tcp://0.tcp.ngrok.io:12345
   ```

### On Client Computer 1:

1. **Copy the project files** (or clone the repository):

   - `client1.py`
   - `client1-data.csv`
   - `model_utils.py`
   - `label_encoders.pkl` (if available)
   - Any other dependencies

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Connect to the server using the ngrok address:**
   ```bash
   python client1.py 0.tcp.ngrok.io:12345
   ```
   (Replace `0.tcp.ngrok.io:12345` with the actual address from your server)

### On Client Computer 2:

1. **Copy the project files** (or clone the repository):

   - `client2.py`
   - `client2-data.csv`
   - `model_utils.py`
   - `label_encoders.pkl` (if available)
   - Any other dependencies

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Connect to the server using the same ngrok address:**
   ```bash
   python client2.py 0.tcp.ngrok.io:12345
   ```
   (Use the same address as Client 1)

## Important Notes

⚠️ **ngrok TCP Address Changes**:

- Free ngrok accounts get a **new random address each time** you restart the server
- You'll need to share the new address with clients each time
- Paid ngrok accounts can use static addresses

⚠️ **Connection Order**:

- Start the server first
- Wait for the ngrok tunnel to be established
- Then start both clients (they can connect in any order)

⚠️ **Network Requirements**:

- All computers need internet access
- No need to be on the same local network
- Clients can be anywhere in the world

## Troubleshooting

### Server Issues:

1. **"ngrok not available" error:**

   ```bash
   pip install pyngrok
   ```

2. **"Could not set ngrok token" error:**

   - Verify your authtoken is correct
   - Check if you've set it via environment variable or command line

3. **Port already in use:**
   ```bash
   python server.py --use-ngrok --port 8081
   ```
   (Use a different port)

### Client Connection Issues:

1. **Connection timeout:**

   - Verify the ngrok address is correct
   - Check if the server is still running
   - Ensure the ngrok tunnel is active

2. **"Connection refused" error:**

   - Server might not be running
   - ngrok tunnel might have closed
   - Check the server terminal for errors

3. **"Address already in use" on server:**
   - Another process might be using port 8080
   - Use a different port with `--port` flag

## Example Workflow

```bash
# Terminal 1: On your laptop (server)
export NGROK_AUTHTOKEN="your_token_here"
python server.py --use-ngrok --port 8080

# Output will show:
# NGROK TUNNEL ACTIVE
# TCP Address: 0.tcp.ngrok.io:12345
#
# Clients can connect using:
#   python client1.py 0.tcp.ngrok.io:12345
#   python client2.py 0.tcp.ngrok.io:12345

# Terminal 2: On Client Computer 1
python client1.py 0.tcp.ngrok.io:12345

# Terminal 3: On Client Computer 2
python client2.py 0.tcp.ngrok.io:12345
```

## Alternative: Using ngrok CLI Directly

If you prefer using ngrok CLI instead of pyngrok:

1. **Install ngrok CLI:**

   - Download from https://ngrok.com/download
   - Or: `brew install ngrok/ngrok/ngrok` (macOS)

2. **Set authtoken:**

   ```bash
   ngrok config add-authtoken your_authtoken_here
   ```

3. **Start ngrok tunnel in a separate terminal:**

   ```bash
   ngrok tcp 8080
   ```

4. **Start server without --use-ngrok flag:**

   ```bash
   python server.py --port 8080
   ```

5. **Use the ngrok address shown in the ngrok terminal** for clients
