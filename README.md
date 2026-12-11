# Pharma Pipeline Intelligence Agent 
An agentic AI tool for pharmaceutical competitive intelligence. Given a disease area, it searches ClinicalTrials.gov for active Phase 2 and 3 trials, uses Google Gemini to profile each competing drug's mechanism and development stage, validates the results with built-in guards, and ranks every competitor in a scored threat assessment.

## Setup

1. Install Python 3.10 or later.
2. Download or clone this repository.
3. Install the packages:

       pip install google-genai python-dotenv httpx streamlit

4. Create a file called `.env` in the same folder, containing one line:

       GEMINI_API_KEY=YOUR_API_KEY_HERE

   Get a free key from Google AI Studio: https://aistudio.google.com/app/apikey
   (ClinicalTrials.gov needs no key.)

## Running

Web interface:

    streamlit run pipeline_app.py

Command line demo (psoriasis):

    python pipeline_agent.py --demo

## Files

- `pipeline_agent.py`: the agent (search, Gemini analysis, guards, threat scoring)
- `pipeline_app.py`: the Streamlit web interface
- `ui_preview_*.png`: screenshots of the app
