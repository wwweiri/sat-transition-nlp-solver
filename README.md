# SAT Transitions NLP Solver

## About the Project
A Natural Language Processing (NLP) pipeline designed to solve SAT Reading & Writing questions related to logical transitions (e.g., However, Therefore, Additionally). 

The goal of this project is to build a system that goes beyond simple vocabulary memorization. Instead of just looking for keywords, the model is designed to understand the **logical relationship** between sentences, which is a critical skill for standardized tests and academic reading.

## System Architecture (Two-Stage Cascade Pipeline)
The project evolved from a simple rule-based script into a two-stage machine learning cascade:

1. **Stage 1: Logical Type Classification**
   * **Model:** TF-IDF Vectorizer + Logistic Regression.
   * **Task:** Analyzes the context before and after the blank to predict the underlying logical transition type (e.g., Contrast, Cause/Effect, Addition, Example).
   * **Artifacts:** The trained model and vectorizer are serialized (`.pkl`) to decouple the pipeline stages and allow seamless updates.

2. **Stage 2: Multiple-Choice Selection (Transformer)**
   * **Model:** Fine-tuned `DistilBERT` (`AutoModelForMultipleChoice`).
   * **Task:** Takes the original text, the **predicted logical type from Stage 1**, and 4 multiple-choice options. It then selects the most contextually appropriate transition word.

## Architectural Challenges & Engineering Decisions
Building this pipeline involved several architectural challenges that I had to overcome:

* **Preventing Data Leakage:** In the initial design, Stage 2 was trained using ground-truth labels from the dataset. I realized this was a flawed "End-to-End" approach that would fail in production. I refactored the architecture into a true **Cascade Pipeline**, where Stage 2 learns to rely on the *predictions* of Stage 1, even if Stage 1 makes a mistake.
* **Hardware-Software Constraints (Apple Silicon):** During inference on Apple Silicon (MPS backend), PyTorch threw a `NotImplementedError` due to unsupported dropout operations in scaled dot-product attention. I resolved this by explicitly configuring the Transformer to use the `eager` attention implementation, ensuring hardware compatibility without sacrificing model performance.
* **Module Decoupling:** Instead of writing a monolithic script, I separated the project into two distinct pipelines (`simple_dataset_pipeline` and `cascade_pipeline`). Models are saved as artifacts and loaded across pipelines, demonstrating an understanding of MLOps principles.

## Results & Limitations
**Success on Unseen Data:**
The pipeline successfully generalizes to new, unseen examples. For instance:
* **Input:** *"I forgot to bring my wallet. ___, I couldn't pay for dinner."*
* **Stage 1 Output:** `Cause/Effect`
* **Stage 2 Output:** `Consequently` (Correctly selected from: However, Consequently, For instance, Furthermore).

**Expected Limitations (Overfitting):**
I anticipated a significant limitation: the current training dataset consists of only 15 manually structured examples. Because DistilBERT has millions of parameters, it quickly **overfits** the training data (Training Loss dropped to 0.004). While the model successfully demonstrates the architectural proof-of-concept, it requires a much larger dataset (500+ examples) to achieve state-of-the-art accuracy and robust generalization.

## Technologies Used
* **Python 3.12**
* **Pandas & NumPy** (Data manipulation)
* **Scikit-learn** (TF-IDF, Logistic Regression, Model Serialization)
* **Hugging Face Transformers & PyTorch** (DistilBERT fine-tuning, Multiple Choice QA)
* **Git** (Version control and development)