"""
Metrics storage for federated learning server
Stores metrics and logs that can be accessed by the web interface
"""
import json
from datetime import datetime
from typing import Dict, List, Any
from collections import defaultdict
import threading

class MetricsStorage:
    """Thread-safe storage for federated learning metrics and logs"""
    
    def __init__(self):
        self.lock = threading.Lock()
        self.metrics = {
            "rounds": [],
            "clients": {},
            "aggregated": {},
            "logs": [],
            "start_time": None,
            "end_time": None,
            "total_rounds": 0,
            "total_clients": 0
        }
    
    def add_log(self, message: str, level: str = "INFO"):
        """Add a log message"""
        with self.lock:
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "level": level,
                "message": message
            }
            self.metrics["logs"].append(log_entry)
            # Keep only last 1000 logs
            if len(self.metrics["logs"]) > 1000:
                self.metrics["logs"] = self.metrics["logs"][-1000:]
    
    def add_round_metrics(self, round_num: int, client_metrics: List[Dict], aggregated_metrics: Dict = None):
        """Add metrics for a round"""
        with self.lock:
            round_data = {
                "round": round_num,
                "timestamp": datetime.now().isoformat(),
                "clients": client_metrics,
                "aggregated": aggregated_metrics or {}
            }
            
            # Update or append round data
            if round_num < len(self.metrics["rounds"]):
                self.metrics["rounds"][round_num] = round_data
            else:
                self.metrics["rounds"].append(round_data)
            
            # Update client-specific metrics
            for client_metric in client_metrics:
                client_id = client_metric.get("client_id", "unknown")
                if client_id not in self.metrics["clients"]:
                    self.metrics["clients"][client_id] = {
                        "rounds": [],
                        "total_samples": 0,
                        "avg_mae": 0,
                        "avg_rmse": 0
                    }
                
                self.metrics["clients"][client_id]["rounds"].append({
                    "round": round_num,
                    "mae": client_metric.get("mae", 0),
                    "rmse": client_metric.get("rmse", 0),
                    "samples": client_metric.get("num_samples", 0)
                })
                
                # Update totals
                client_data = self.metrics["clients"][client_id]
                if client_metric.get("num_samples"):
                    client_data["total_samples"] += client_metric["num_samples"]
    
    def update_aggregated_metrics(self, round_num: int, metrics: Dict):
        """Update aggregated metrics for a round"""
        with self.lock:
            if round_num < len(self.metrics["rounds"]):
                self.metrics["rounds"][round_num]["aggregated"].update(metrics)
            else:
                self.metrics["aggregated"][round_num] = metrics
    
    def set_start_time(self):
        """Set the start time"""
        with self.lock:
            self.metrics["start_time"] = datetime.now().isoformat()
    
    def set_end_time(self):
        """Set the end time"""
        with self.lock:
            self.metrics["end_time"] = datetime.now().isoformat()
    
    def set_total_rounds(self, rounds: int):
        """Set total number of rounds"""
        with self.lock:
            self.metrics["total_rounds"] = rounds
    
    def set_total_clients(self, clients: int):
        """Set total number of clients"""
        with self.lock:
            self.metrics["total_clients"] = clients
    
    def get_metrics(self) -> Dict:
        """Get all metrics"""
        with self.lock:
            # Calculate summary statistics
            summary = {
                "total_rounds": len(self.metrics["rounds"]),
                "total_clients": len(self.metrics["clients"]),
                "start_time": self.metrics["start_time"],
                "end_time": self.metrics["end_time"],
                "clients": {}
            }
            
            # Calculate per-client averages
            for client_id, client_data in self.metrics["clients"].items():
                rounds = client_data["rounds"]
                if rounds:
                    avg_mae = sum(r["mae"] for r in rounds) / len(rounds)
                    avg_rmse = sum(r["rmse"] for r in rounds) / len(rounds)
                    summary["clients"][client_id] = {
                        "total_samples": client_data["total_samples"],
                        "avg_mae": round(avg_mae, 2),
                        "avg_rmse": round(avg_rmse, 2),
                        "rounds_participated": len(rounds)
                    }
            
            # Calculate global averages across all rounds
            all_mae = []
            all_rmse = []
            for round_data in self.metrics["rounds"]:
                for client_metric in round_data.get("clients", []):
                    if "mae" in client_metric:
                        all_mae.append(client_metric["mae"])
                    if "rmse" in client_metric:
                        all_rmse.append(client_metric["rmse"])
            
            summary["global_avg_mae"] = round(sum(all_mae) / len(all_mae), 2) if all_mae else 0
            summary["global_avg_rmse"] = round(sum(all_rmse) / len(all_rmse), 2) if all_rmse else 0
            
            return {
                "summary": summary,
                "rounds": self.metrics["rounds"],
                "clients": self.metrics["clients"],
                "logs": self.metrics["logs"][-100:]  # Return last 100 logs
            }
    
    def get_logs(self, limit: int = 100) -> List[Dict]:
        """Get recent logs"""
        with self.lock:
            return self.metrics["logs"][-limit:]
    
    def clear(self):
        """Clear all metrics"""
        with self.lock:
            self.metrics = {
                "rounds": [],
                "clients": {},
                "aggregated": {},
                "logs": [],
                "start_time": None,
                "end_time": None,
                "total_rounds": 0,
                "total_clients": 0
            }

# Global metrics storage instance
metrics_storage = MetricsStorage()

