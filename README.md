Start a virtual environment.
In that run the command "pip install -r requirements.txt"
Then run ingestion.py file
Then run model_trainer.py file.
Then open command prompt and go to the folder in which you have saved the project and run the following command "uvicorn backend.main:app"
Then in your terminal run the following command "streamlit run dashboard/dashboard.py"
