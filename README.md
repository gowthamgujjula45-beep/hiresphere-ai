# HireSphere AI

AI-powered career assistance platform built using Python and Flask.

## Features
1. Resume Analyzer
2. Job Match Finder
3. Skill Gap Detector
4. Career Roadmap
5. Interview Preparation
6. Career Insights

## Technologies
- Python 3.12
- Flask
- Pandas
- NumPy
- Matplotlib
- PyPDF

## Installation

Clone the repository and open its folder.

Create a virtual environment:

python -m venv .venv

Activate it:

.\.venv\Scripts\Activate.ps1

Install dependencies:

pip install -r requirements.txt

## Dataset

The Job Match Finder and Career Insights require:

data/raw/naukri_com-job_sample.csv

Obtain this dataset from an authorized source and place it in the specified folder.

Private resume datasets are not included.

## Run Application

python -m src.flask_app

Open http://127.0.0.1:5001/

## Disclaimer

Career recommendations are informational and do not guarantee employment.
