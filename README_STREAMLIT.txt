Extract the entire ZIP. Open the deployment folder. Double-click START_APP.bat, or run these commands in PowerShell from that folder:
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
Open the local URL printed in the terminal (usually http://localhost:8501). Click Predict Strength. Change inputs and click again to generate fresh predictions. Keep the terminal open. Ctrl+C stops the server.
Original model, helper, config and serving code are unchanged. PyArrow and Streamlit were added to requirements. The existing release record describes the original release, not this UI extension. The UI has not been runtime-tested in the original training environment.
