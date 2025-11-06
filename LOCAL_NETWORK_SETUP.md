# Connecting Clients on Same WiFi Network

This guide explains how to connect your two clients to the server when all devices are on the same WiFi network.

## Quick Start

### Step 1: Start the Server

On your server machine (your laptop), simply run:

```bash
python server.py
```

**The server will automatically detect and display your local IP address!**

You'll see output like:

```
============================================================
LOCAL NETWORK CONNECTION
============================================================
✓ Detected local IP: 192.168.1.100

Clients on the same WiFi should connect using:
  python client1.py 192.168.1.100:8080
  python client2.py 192.168.1.100:8080
============================================================
```

### Step 2: Connect Client 1

On the first client machine, run:

```bash
python client1.py 192.168.1.100:8080
```

(Replace `192.168.1.100` with the IP address shown by your server)

### Step 3: Connect Client 2

On the second client machine, run:

```bash
python client2.py 192.168.1.100:8080
```

(Use the same IP address as Client 1)

## That's It! 🎉

Once both clients connect, the server will automatically:

1. Wait for both clients to be ready
2. Send initial model parameters to each client
3. Each client trains on their local data
4. Server aggregates the model updates
5. Process repeats for the configured number of rounds

## Troubleshooting

### "Connection refused" or "Connection timeout"

1. **Check if server is running**: Make sure the server terminal shows "Waiting for clients to connect..."

2. **Verify IP address**: Double-check the IP address shown by the server matches what you're using

3. **Check firewall**: Your server's firewall might be blocking port 8080

   - **macOS**: System Settings → Network → Firewall → Options → Allow incoming connections
   - **Linux**: `sudo ufw allow 8080` or check iptables
   - **Windows**: Windows Defender Firewall → Allow an app → Python

4. **Verify same network**: All devices must be on the same WiFi network

   - Check WiFi name on all devices
   - Try pinging the server from a client: `ping 192.168.1.100` (replace with your server IP)

5. **Port already in use**: If port 8080 is busy, use a different port:
   ```bash
   python server.py --port 8081
   ```
   Then clients connect with: `python client1.py 192.168.1.100:8081`

### Can't find IP address automatically?

If the server can't auto-detect your IP, find it manually:

**macOS/Linux:**

```bash
ifconfig | grep "inet " | grep -v 127.0.0.1
```

**Windows:**

```bash
ipconfig
```

Look for an IP address starting with `192.168.` or `10.` (not `127.0.0.1`)

## How It Works

- The server listens on `0.0.0.0:8080`, which means it accepts connections from any network interface
- Clients connect using the server's local IP address (e.g., `192.168.1.100:8080`)
- All communication happens over your local WiFi network
- No internet required (except for initial package installation)
- Data stays on each client - only model parameters are shared

## Comparison: Local Network vs Ngrok

| Feature  | Local Network (Same WiFi) | Ngrok                  |
| -------- | ------------------------- | ---------------------- |
| Speed    | ⚡ Fast                   | 🐢 Slower              |
| Setup    | Simple (just need IP)     | Requires ngrok account |
| Network  | Same WiFi required        | Works anywhere         |
| Internet | Not needed                | Required               |
| Best for | Same location             | Remote testing         |

## Next Steps

- Monitor training progress in the server terminal
- Check client terminals for training metrics (MAE, RMSE)
- The global model is saved to `xgboost_model.pkl` after training
