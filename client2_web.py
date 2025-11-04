"""
Web interface for Client 2 to add/upload crop data and make predictions
Tabbed interface with prediction monitoring
"""
from fastapi import FastAPI, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pandas as pd
import os
from datetime import datetime
import uvicorn
from prediction_utils import predict_price, load_global_model
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="Client 2 - Crop Data Entry & Predictions")

# Data file for client 2
CLIENT_DATA_FILE = "client2-data.csv"

# Example predictions to monitor (same as client1 for consistency)
EXAMPLE_PREDICTIONS = [
    {
        "name": "Example 1: Rice in Maharashtra",
        "state": "Maharashtra",
        "district": "Pune",
        "market": "Pune",
        "commodity": "Rice",
        "date": "15/01/2025"
    },
    {
        "name": "Example 2: Wheat in Punjab",
        "state": "Punjab",
        "district": "Ludhiana",
        "market": "Ludhiana",
        "commodity": "Wheat",
        "date": "20/01/2025"
    },
    {
        "name": "Example 3: Potato in West Bengal",
        "state": "West Bengal",
        "district": "Kolkata",
        "market": "Kolkata",
        "commodity": "Potato",
        "date": "25/01/2025"
    }
]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Client 2 - Crop Data & Predictions</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: Arial, sans-serif;
            background-color: white;
            color: black;
            padding: 20px;
            max-width: 1400px;
            margin: 0 auto;
        }
        h1 {
            border-bottom: 2px solid black;
            padding-bottom: 10px;
            margin-bottom: 30px;
        }
        .tabs {
            display: flex;
            border-bottom: 2px solid black;
            margin-bottom: 20px;
        }
        .tab {
            padding: 15px 30px;
            cursor: pointer;
            background-color: #f0f0f0;
            border: 1px solid black;
            border-bottom: none;
            margin-right: 5px;
            font-weight: bold;
        }
        .tab.active {
            background-color: black;
            color: white;
        }
        .tab:hover {
            background-color: #333;
            color: white;
        }
        .tab-content {
            display: none;
        }
        .tab-content.active {
            display: block;
        }
        .section {
            margin-bottom: 40px;
            border: 1px solid black;
            padding: 20px;
        }
        .section h2 {
            margin-bottom: 20px;
            border-bottom: 1px solid black;
            padding-bottom: 10px;
        }
        .form-group {
            margin-bottom: 15px;
        }
        label {
            display: block;
            margin-bottom: 5px;
            font-weight: bold;
        }
        input, select {
            width: 100%;
            padding: 8px;
            border: 1px solid black;
            font-size: 14px;
        }
        button {
            background-color: black;
            color: white;
            padding: 10px 20px;
            border: none;
            cursor: pointer;
            font-size: 16px;
            margin-top: 10px;
        }
        button:hover {
            background-color: #333;
        }
        .prediction-result {
            background-color: #f0f0f0;
            border: 2px solid black;
            padding: 15px;
            margin: 10px 0;
            border-radius: 5px;
        }
        .prediction-result h3 {
            margin-bottom: 10px;
            color: black;
        }
        .prediction-value {
            font-size: 24px;
            font-weight: bold;
            color: black;
            margin: 10px 0;
        }
        .example-prediction {
            background-color: #f0f0f0;
            border: 1px solid black;
            padding: 15px;
            margin: 10px 0;
        }
        .example-prediction h4 {
            margin-bottom: 10px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }
        th, td {
            border: 1px solid black;
            padding: 8px;
            text-align: left;
        }
        th {
            background-color: black;
            color: white;
        }
        .refresh-btn {
            background-color: black;
            color: white;
        }
        .refresh-btn:hover {
            background-color: #333;
        }
    </style>
</head>
<body>
    <h1>Client 2 - Crop Price Data Entry & Predictions</h1>
    
    <div class="tabs">
        <div class="tab active" onclick="switchTab('data')">Data Entry</div>
        <div class="tab" onclick="switchTab('predictions')">Predictions</div>
        <div class="tab" onclick="switchTab('recent')">Recent Entries</div>
    </div>
    
    <!-- Data Entry Tab -->
    <div id="data" class="tab-content active">
        <div class="section">
            <h2>Add New Crop Entry</h2>
            <form id="addForm" method="post" action="/add" onsubmit="submitForm(event, 'addForm')">
                <div class="form-group">
                    <label>State:</label>
                    <input type="text" name="state" required>
                </div>
                <div class="form-group">
                    <label>District:</label>
                    <input type="text" name="district" required>
                </div>
                <div class="form-group">
                    <label>Market:</label>
                    <input type="text" name="market" required>
                </div>
                <div class="form-group">
                    <label>Commodity:</label>
                    <input type="text" name="commodity" required>
                </div>
                <div class="form-group">
                    <label>Variety:</label>
                    <input type="text" name="variety" required>
                </div>
                <div class="form-group">
                    <label>Grade:</label>
                    <input type="text" name="grade" required>
                </div>
                <div class="form-group">
                    <label>Arrival Date (DD/MM/YYYY):</label>
                    <input type="text" name="arrival_date" placeholder="DD/MM/YYYY" required>
                </div>
                <div class="form-group">
                    <label>Min Price:</label>
                    <input type="number" name="min_price" step="0.01" required>
                </div>
                <div class="form-group">
                    <label>Max Price:</label>
                    <input type="number" name="max_price" step="0.01" required>
                </div>
                <div class="form-group">
                    <label>Modal Price:</label>
                    <input type="number" name="modal_price" step="0.01" required>
                </div>
                <div class="form-group">
                    <label>Commodity Code:</label>
                    <input type="number" name="commodity_code" required>
                </div>
                <button type="submit">Add Entry</button>
            </form>
        </div>
        
        <div class="section">
            <h2>Bulk Upload CSV</h2>
            <form id="uploadForm" method="post" action="/upload" enctype="multipart/form-data" onsubmit="submitForm(event, 'uploadForm')">
                <div class="form-group">
                    <label>Select CSV File:</label>
                    <input type="file" name="file" accept=".csv" required>
                </div>
                <button type="submit">Upload CSV</button>
            </form>
        </div>
    </div>
    
    <!-- Predictions Tab -->
    <div id="predictions" class="tab-content">
        <div class="section">
            <h2>Custom Prediction</h2>
            <form id="predictForm" onsubmit="makePrediction(event)">
                <div class="form-group">
                    <label>State:</label>
                    <input type="text" id="pred_state" required>
                </div>
                <div class="form-group">
                    <label>District:</label>
                    <input type="text" id="pred_district" required>
                </div>
                <div class="form-group">
                    <label>Market:</label>
                    <input type="text" id="pred_market" required>
                </div>
                <div class="form-group">
                    <label>Commodity:</label>
                    <input type="text" id="pred_commodity" required>
                </div>
                <div class="form-group">
                    <label>Date (DD/MM/YYYY):</label>
                    <input type="text" id="pred_date" placeholder="DD/MM/YYYY" required>
                </div>
                <div class="form-group">
                    <label>Min Price (optional):</label>
                    <input type="number" id="pred_min_price" step="0.01">
                </div>
                <div class="form-group">
                    <label>Max Price (optional):</label>
                    <input type="number" id="pred_max_price" step="0.01">
                </div>
                <button type="submit">Predict Price</button>
            </form>
            <div id="customPredictionResult"></div>
        </div>
        
        <div class="section">
            <h2>Example Predictions (Monitor Model Changes)</h2>
            <button class="refresh-btn" onclick="refreshExamples()">Refresh All Predictions</button>
            <div id="examplePredictions">
                Loading example predictions...
            </div>
        </div>
    </div>
    
    <!-- Recent Entries Tab -->
    <div id="recent" class="tab-content">
        <div class="section">
            <h2>Recent Entries (Last 10)</h2>
            <div id="recentEntries">
                Loading...
            </div>
        </div>
    </div>
    
    <script>
        function switchTab(tabName) {
            // Hide all tabs
            document.querySelectorAll('.tab-content').forEach(tab => {
                tab.classList.remove('active');
            });
            document.querySelectorAll('.tab').forEach(tab => {
                tab.classList.remove('active');
            });
            
            // Show selected tab
            document.getElementById(tabName).classList.add('active');
            event.target.classList.add('active');
            
            // Load content if needed
            if (tabName === 'recent') {
                loadRecentEntries();
            } else if (tabName === 'predictions') {
                refreshExamples();
            }
        }
        
        function submitForm(event, formId) {
            event.preventDefault();
            const form = document.getElementById(formId);
            const formData = new FormData(form);
            
            if (formId === 'addForm') {
                fetch('/add', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    alert(data.message);
                    if (data.success) {
                        form.reset();
                        loadRecentEntries();
                    }
                })
                .catch(error => {
                    alert('Error: ' + error);
                });
            } else if (formId === 'uploadForm') {
                fetch('/upload', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    alert(data.message);
                    if (data.success) {
                        form.reset();
                        loadRecentEntries();
                    }
                })
                .catch(error => {
                    alert('Error: ' + error);
                });
            }
        }
        
        function makePrediction(event) {
            event.preventDefault();
            const state = document.getElementById('pred_state').value;
            const district = document.getElementById('pred_district').value;
            const market = document.getElementById('pred_market').value;
            const commodity = document.getElementById('pred_commodity').value;
            const date = document.getElementById('pred_date').value;
            const minPrice = document.getElementById('pred_min_price').value;
            const maxPrice = document.getElementById('pred_max_price').value;
            
            const params = new URLSearchParams({
                state: state,
                district: district,
                market: market,
                commodity: commodity,
                date: date
            });
            
            if (minPrice) params.append('min_price', minPrice);
            if (maxPrice) params.append('max_price', maxPrice);
            
            fetch('/predict?' + params.toString())
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        document.getElementById('customPredictionResult').innerHTML = `
                            <div class="prediction-result">
                                <h3>Prediction Result</h3>
                                <p><strong>Input:</strong> ${state}, ${district}, ${market}, ${commodity}</p>
                                <p><strong>Date:</strong> ${date}</p>
                                <div class="prediction-value">Predicted Price: ₹${data.prediction.toFixed(2)}</div>
                                <p><small>Timestamp: ${new Date().toLocaleString()}</small></p>
                            </div>
                        `;
                    } else {
                        document.getElementById('customPredictionResult').innerHTML = `
                            <div class="prediction-result" style="border-color: red;">
                                <p>Error: ${data.message}</p>
                            </div>
                        `;
                    }
                })
                .catch(error => {
                    document.getElementById('customPredictionResult').innerHTML = `
                        <div class="prediction-result" style="border-color: red;">
                            <p>Error: ${error}</p>
                        </div>
                    `;
                });
        }
        
        function refreshExamples() {
            const container = document.getElementById('examplePredictions');
            container.innerHTML = 'Loading...';
            
            const examples = """ + str(EXAMPLE_PREDICTIONS).replace("'", '"') + """;
            
            Promise.all(examples.map(example => {
                const params = new URLSearchParams({
                    state: example.state,
                    district: example.district,
                    market: example.market,
                    commodity: example.commodity,
                    date: example.date
                });
                
                return fetch('/predict?' + params.toString())
                    .then(response => response.json())
                    .then(data => ({ example, data }));
            }))
            .then(results => {
                let html = '';
                results.forEach(({example, data}) => {
                    if (data.success) {
                        html += `
                            <div class="example-prediction">
                                <h4>${example.name}</h4>
                                <p><strong>Location:</strong> ${example.state}, ${example.district}, ${example.market}</p>
                                <p><strong>Commodity:</strong> ${example.commodity}</p>
                                <p><strong>Date:</strong> ${example.date}</p>
                                <div class="prediction-value">₹${data.prediction.toFixed(2)}</div>
                                <p><small>Last updated: ${new Date().toLocaleString()}</small></p>
                            </div>
                        `;
                    } else {
                        html += `
                            <div class="example-prediction">
                                <h4>${example.name}</h4>
                                <p style="color: red;">Error: ${data.message}</p>
                            </div>
                        `;
                    }
                });
                container.innerHTML = html;
            })
            .catch(error => {
                container.innerHTML = '<p>Error loading predictions: ' + error + '</p>';
            });
        }
        
        function loadRecentEntries() {
            fetch('/recent')
                .then(response => response.json())
                .then(data => {
                    if (data.entries && data.entries.length > 0) {
                        let html = '<table><thead><tr>';
                        const headers = Object.keys(data.entries[0]);
                        headers.forEach(h => html += '<th>' + h + '</th>');
                        html += '</tr></thead><tbody>';
                        data.entries.forEach(entry => {
                            html += '<tr>';
                            headers.forEach(h => html += '<td>' + entry[h] + '</td>');
                            html += '</tr>';
                        });
                        html += '</tbody></table>';
                        html += '<p>Total entries: ' + data.total + '</p>';
                        document.getElementById('recentEntries').innerHTML = html;
                    } else {
                        document.getElementById('recentEntries').innerHTML = '<p>No entries found.</p>';
                    }
                })
                .catch(error => {
                    document.getElementById('recentEntries').innerHTML = '<p>Error loading entries.</p>';
                });
        }
        
        // Load recent entries on page load
        loadRecentEntries();
        
        // Auto-refresh examples every 30 seconds
        setInterval(() => {
            if (document.getElementById('predictions').classList.contains('active')) {
                refreshExamples();
            }
        }, 30000);
    </script>
</body>
</html>
"""

def ensure_data_file():
    """Ensure the client data file exists with headers"""
    if not os.path.exists(CLIENT_DATA_FILE):
        df = pd.DataFrame(columns=[
            'State', 'District', 'Market', 'Commodity', 'Variety', 'Grade',
            'Arrival_Date', 'Min_Price', 'Max_Price', 'Modal_Price', 'Commodity_Code'
        ])
        df.to_csv(CLIENT_DATA_FILE, index=False)

def load_historical_data():
    """Load historical data for predictions"""
    try:
        if os.path.exists(CLIENT_DATA_FILE):
            df = pd.read_csv(CLIENT_DATA_FILE)
            if len(df) > 0:
                # Prepare data similar to training
                from model_utils import load_label_encoders, prepare_features_for_training
                try:
                    label_encoders = load_label_encoders()
                    X, y, _ = prepare_features_for_training(df.copy(), label_encoders)
                    # Add back the encoded columns and Modal_Price
                    df_encoded = df.copy()
                    for col in ['State', 'District', 'Market', 'Commodity']:
                        if col in df_encoded.columns and col in label_encoders:
                            df_encoded[col] = df_encoded[col].astype(str)
                            known_categories = set(label_encoders[col].classes_)
                            df_encoded[col] = df_encoded[col].apply(
                                lambda x: x if x in known_categories else label_encoders[col].classes_[0]
                            )
                            df_encoded[col] = label_encoders[col].transform(df_encoded[col])
                    return df_encoded
                except:
                    return None
    except:
        pass
    return None

@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the main page"""
    ensure_data_file()
    return HTML_TEMPLATE

@app.post("/add")
async def add_entry(
    state: str = Form(...),
    district: str = Form(...),
    market: str = Form(...),
    commodity: str = Form(...),
    variety: str = Form(...),
    grade: str = Form(...),
    arrival_date: str = Form(...),
    min_price: float = Form(...),
    max_price: float = Form(...),
    modal_price: float = Form(...),
    commodity_code: int = Form(...)
):
    """Add a new entry to the CSV"""
    try:
        ensure_data_file()
        
        # Read existing data
        df = pd.read_csv(CLIENT_DATA_FILE)
        
        # Add new entry
        new_entry = {
            'State': state,
            'District': district,
            'Market': market,
            'Commodity': commodity,
            'Variety': variety,
            'Grade': grade,
            'Arrival_Date': arrival_date,
            'Min_Price': min_price,
            'Max_Price': max_price,
            'Modal_Price': modal_price,
            'Commodity_Code': commodity_code
        }
        
        df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
        df.to_csv(CLIENT_DATA_FILE, index=False)
        
        return JSONResponse({
            "success": True,
            "message": f"Entry added successfully. Total entries: {len(df)}"
        })
    except Exception as e:
        return JSONResponse({
            "success": False,
            "message": f"Error adding entry: {str(e)}"
        }, status_code=500)

@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    """Upload and append CSV file"""
    try:
        ensure_data_file()
        
        # Read uploaded file
        contents = await file.read()
        new_df = pd.read_csv(pd.io.common.BytesIO(contents))
        
        # Validate columns
        required_columns = [
            'State', 'District', 'Market', 'Commodity', 'Variety', 'Grade',
            'Arrival_Date', 'Min_Price', 'Max_Price', 'Modal_Price', 'Commodity_Code'
        ]
        
        if not all(col in new_df.columns for col in required_columns):
            return JSONResponse({
                "success": False,
                "message": f"CSV must contain columns: {', '.join(required_columns)}"
            }, status_code=400)
        
        # Read existing data
        existing_df = pd.read_csv(CLIENT_DATA_FILE)
        
        # Append new data
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        combined_df.to_csv(CLIENT_DATA_FILE, index=False)
        
        return JSONResponse({
            "success": True,
            "message": f"Uploaded {len(new_df)} entries. Total entries: {len(combined_df)}"
        })
    except Exception as e:
        return JSONResponse({
            "success": False,
            "message": f"Error uploading file: {str(e)}"
        }, status_code=500)

@app.get("/recent")
async def get_recent():
    """Get recent entries"""
    try:
        ensure_data_file()
        df = pd.read_csv(CLIENT_DATA_FILE)
        
        # Get last 10 entries
        recent = df.tail(10).to_dict('records')
        
        return JSONResponse({
            "success": True,
            "entries": recent,
            "total": len(df)
        })
    except Exception as e:
        return JSONResponse({
            "success": False,
            "message": str(e)
        }, status_code=500)

@app.get("/predict")
async def predict(
    state: str,
    district: str,
    market: str,
    commodity: str,
    date: str,
    min_price: float = None,
    max_price: float = None
):
    """Make a price prediction"""
    try:
        historical_data = load_historical_data()
        prediction, metadata = predict_price(
            state, district, market, commodity, date,
            min_price, max_price, historical_data
        )
        
        return JSONResponse({
            "success": True,
            "prediction": prediction,
            "metadata": metadata
        })
    except Exception as e:
        return JSONResponse({
            "success": False,
            "message": str(e)
        }, status_code=500)

if __name__ == "__main__":
    print("Starting Client 2 Web Interface on http://localhost:5003")
    print("Access the dashboard at http://localhost:5003")
    uvicorn.run(app, host="0.0.0.0", port=5003)
