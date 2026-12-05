"""Entry point: launches the live Streamlit demo.  Usage: python main.py"""
import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"], check=False)