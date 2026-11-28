# SAT Transitions NLP Solver

## About the Project
A Natural Language Processing (NLP) pipeline designed to solve SAT Reading & Writing questions related to logical transitions (e.g., However, Therefore, Additionally). 

The goal of this project is to build a system that not only memorizes vocabulary but understands the logical relationship between sentences. 

## How it Works
The pipeline consists of two steps:
1. **Classification:** Uses a Machine Learning model (TF-IDF + Logistic Regression) to analyze the context before and after the blank and predict the logical transition type (Contrast, Cause/Effect, Addition, Example, Sequence, Summary).
2. **Selection:** Uses a rule-based dictionary mapping to select the correct transition word from the provided multiple-choice options based on the predicted type.

## Technologies Used
* Python
* Pandas (Data manipulation)
* Scikit-learn (Machine Learning)