# Federated Learning Crop Price Prediction System

## 10-Slide Presentation

---

## Slide 1: Project Overview

- Federated learning system for collaborative crop price prediction without data sharing
- XGBoost regression models with custom Federated Averaging (FedAvg) strategy
- 200,000+ row dataset distributed across 2 clients (~100,000 rows each)
- Complete end-to-end solution: server aggregation, client training, web interfaces, and production API
- Dual deployment: local network (WiFi) and global ngrok tunneling for remote access

---

## Slide 2: Problem Statement & Motivation

- Agricultural price prediction requires regional data, but farmers/distributors can't share sensitive pricing information
- Traditional centralized ML requires uploading all data to cloud servers - privacy and data sovereignty concerns
- Regional price variations mean local models outperform global models, but lack collective intelligence
- Edge devices and distributed locations need collaborative learning without internet dependency
- Gap in market: No privacy-preserving, federated learning solution for agricultural price prediction

---

## Slide 3: Technical Architecture

- Server: Flower framework (flwr 1.8.0+) with custom FedAvgStrategy for XGBoost parameter aggregation
- Clients: Independent Flower NumPyClient instances training XGBoost models (n_estimators=100, max_depth=6, LR=0.1)
- Model Parameters Aggregated: Feature importance arrays, n_estimators, max_depth, learning_rate (4 parameter groups)
- Training Flow: Server sends initial params → Clients train locally → Aggregate updates → Distribute global model
- Minimum 2 clients required (configurable), supports weighted averaging based on sample counts

---

## Slide 4: Dataset & Training Configuration

- Training Data: 200,000+ rows split into client1-data.csv (~100,000) and client2-data.csv (~100,000)
- Features: 15 engineered features from 5 inputs (State, District, Market, Commodity, Date)
- Feature Engineering: Lag prices (1, 7, 30 days), moving averages (7, 30 days), temporal features (day/week/year)
- Training Setup: XGBoost regressor, train/val split (80/20), local training per client, federated aggregation
- Training Time: 1-5 minutes per round depending on dataset size, configurable rounds (default: 1)

---

## Slide 5: Model Performance Results

- Metrics Tracked: MAE (Mean Absolute Error), RMSE (Root Mean Squared Error) for training and validation
- Per-Client Metrics: Individual client performance tracking with client_id identification
- Aggregated Metrics: Weighted averages across clients based on sample counts
- Model Size: XGBoost model with 100 trees, ~15 feature inputs, serialized as pickle (~few MB)
- Federated Efficiency: Successfully aggregates 2+ client updates, synchronizes global state, handles failures gracefully

---

## Slide 6: Understanding Key Metrics

- Prediction Pipeline: 5 user inputs → 15 engineered features → XGBoost inference → Price prediction (INR)
- Feature Engineering: Categorical encoding (State/District/Market/Commodity) + temporal + lag + moving averages
- Model Parameters: Feature importance (15-dim array), n_estimators (int), max_depth (int), learning_rate (float)
- Aggregation Method: Weighted average of parameters based on client sample counts (not simple mean)
- Confidence Scoring: 5-factor system (data availability 0-30, trend consistency 0-25, recency 0-20, volatility 0-15, model reliability 0-10) = 0-100 score

---

## Slide 7: System Implementation

- Backend: Flask API (port 5001) for predictions, FastAPI web interfaces (ports 5002, 5003) for data entry
- Server: Flower server (port 8080) with ngrok support, TCP tunneling for remote clients
- Frontend: Tabbed web interfaces with manual entry forms, CSV bulk upload, prediction monitoring, recent entries view
- Real-time Features: Dual-model inference (training + prediction), comprehensive metrics dashboard, JSON export
- Black & white minimalist UI showing: predictions, confidence scores, inference time, model parameters, historical trends

---

## Slide 8: Deployment & Connectivity Solutions

- Local Network: Direct IP connection (e.g., 192.168.1.100:8080) for same WiFi, <50ms latency, no internet required
- Ngrok Tunneling: Automatic TCP tunnel creation, public URLs (0.tcp.ngrok.io:12345), works across any network
- Connection Types: Automatic detection (local vs ngrok), robust error handling, retry logic, troubleshooting guidance
- Server Requirements: Python 3.10+, 4GB RAM, network connectivity, ~500MB storage
- Client Requirements: Python 3.10+, 2GB RAM, local dataset files, network connectivity (local or internet)

---

## Slide 9: Real-World Applications & Impact

- Agricultural Cooperatives: Multiple regional offices collaborate on price models without sharing competitive data
- Government Agencies: State-level agricultural departments share insights while maintaining data sovereignty
- Market Analysts: Distributed analysts contribute to global price prediction model without exposing proprietary data
- Farmers: Access improved price predictions from collective learning while keeping their pricing data private
- Research Institutions: Collaborative ML research on agricultural economics with privacy-preserving federated learning

---

## Slide 10: Limitations, Future Work & Next Steps

- Current Limitations: Hardcoded to 2 clients minimum, missing metrics_storage.py module, no persistent metrics storage, XGBoost parameter averaging (not true weight averaging like neural networks)
- Future Enhancements: Support N>2 clients, implement differential privacy, add model versioning, adaptive learning rate scheduling, support neural network models
- Next Steps: Create metrics_storage.py module, implement persistent metrics database, add real-time dashboard, deploy to production with load balancing, conduct multi-client testing
- Production Roadmap: Server infrastructure (DevOps Team - in progress), model enhancements (ML Engineering Team - planned), product features (Product Team - roadmap)
- Ownership: Federated learning server (complete), client implementations (complete), web interfaces (complete), production API (complete), metrics dashboard (pending), multi-client support (planned)

---
