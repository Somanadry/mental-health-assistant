codetech intern id : CITS660

Mental Health Assistant
Project Overview

An NLP-based Mental Health Assistant that detects emotions from user text and provides supportive suggestions using Machine Learning.

Technologies Used
Python
Scikit-learn
NLTK
Streamlit
Pandas
Joblib
Features
Emotion detection from text
TF-IDF text vectorization
Multinomial Naive Bayes classifier
Supportive suggestions
Interactive Streamlit interface

Project Structure
mental-health-assistant/
├── app.py
├── train_model.py
├── prepare_data.py
├── requirements.txt
├── README.md
├── data/
├── models/
├── utils/
└── screenshots/


Installation
pip install -r requirements.txt
Run Model Training
python train_model.py
Run Application
streamlit run app.py
Sample Output

Input:

I am feeling lonely and stressed.

Output:

Emotion: Sadness
Suggestion: Try talking to someone you trust and take short breaks.
