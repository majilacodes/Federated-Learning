"""
Verification script to check if all components are set up correctly
"""
import os
import sys

def check_file(filepath, description):
    """Check if a file exists"""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        print(f"✅ {description}: {filepath} ({size:,} bytes)")
        return True
    else:
        print(f"❌ {description}: {filepath} - NOT FOUND")
        return False

def check_import(module_name):
    """Check if a module can be imported"""
    try:
        __import__(module_name)
        print(f"✅ Import {module_name}: OK")
        return True
    except ImportError as e:
        print(f"❌ Import {module_name}: FAILED - {e}")
        return False

def main():
    print("=" * 60)
    print("Federated Learning System - Setup Verification")
    print("=" * 60)
    print()
    
    # Check required files
    print("Checking required files...")
    files_ok = True
    files_ok &= check_file("server.py", "Server script")
    files_ok &= check_file("client1.py", "Client 1 script")
    files_ok &= check_file("client2.py", "Client 2 script")
    files_ok &= check_file("client1_web.py", "Client 1 web interface")
    files_ok &= check_file("client2_web.py", "Client 2 web interface")
    files_ok &= check_file("model_utils.py", "Model utilities")
    files_ok &= check_file("client1-data.csv", "Client 1 dataset")
    files_ok &= check_file("client2-data.csv", "Client 2 dataset")
    files_ok &= check_file("dataset.csv", "Original dataset")
    files_ok &= check_file("requirements.txt", "Requirements file")
    print()
    
    # Check Python imports
    print("Checking Python imports...")
    imports_ok = True
    imports_ok &= check_import("flwr")
    imports_ok &= check_import("fastapi")
    imports_ok &= check_import("xgboost")
    imports_ok &= check_import("pandas")
    imports_ok &= check_import("numpy")
    imports_ok &= check_import("sklearn")
    imports_ok &= check_import("uvicorn")
    print()
    
    # Check dataset sizes
    print("Checking dataset sizes...")
    try:
        import pandas as pd
        if os.path.exists("client1-data.csv"):
            df1 = pd.read_csv("client1-data.csv")
            print(f"✅ Client 1 dataset: {len(df1):,} rows")
        if os.path.exists("client2-data.csv"):
            df2 = pd.read_csv("client2-data.csv")
            print(f"✅ Client 2 dataset: {len(df2):,} rows")
        if os.path.exists("dataset.csv"):
            df_orig = pd.read_csv("dataset.csv")
            print(f"✅ Original dataset: {len(df_orig):,} rows")
    except Exception as e:
        print(f"❌ Error checking datasets: {e}")
    print()
    
    # Summary
    print("=" * 60)
    if files_ok and imports_ok:
        print("✅ Setup verification PASSED!")
        print()
        print("Next steps:")
        print("1. Find your server IP address: ifconfig | grep 'inet '")
        print("2. Start server: python server.py")
        print("3. Start clients: python client1.py SERVER_IP:8080")
        print("4. Start web interfaces: python client1_web.py")
        return 0
    else:
        print("❌ Setup verification FAILED!")
        print()
        if not files_ok:
            print("Missing files detected. Run split_dataset.py if needed.")
        if not imports_ok:
            print("Missing dependencies. Run: pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    sys.exit(main())

