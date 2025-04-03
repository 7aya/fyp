# .streamlit_app_runner.py
import os
import sys

# Add the project root to the Python path
sys.path.append(os.path.dirname(__file__))

# Now launch Streamlit
from streamlit.web import cli as stcli
import visualization.live_dashboard

if __name__ == "__main__":
    sys.argv = ["streamlit", "run", "visualization/live_dashboard.py"]
    sys.exit(stcli.main())

