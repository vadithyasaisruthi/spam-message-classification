# Spam Message Classification using NLP

## Overview

This project implements a machine learning model to classify SMS messages as spam or ham (legitimate messages). It uses Natural Language Processing (NLP), TF-IDF feature extraction and the Multinomial Naive Bayes classification algorithm.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Natural Language Processing
- TF-IDF
- Multinomial Naive Bayes

## Project Workflow

1. Load the SMS Spam Collection dataset.
2. Preprocess the text messages.
3. Split the dataset into training and testing sets.
4. Convert text into numerical features using TF-IDF.
5. Train the Multinomial Naive Bayes classifier.
6. Evaluate the model using classification metrics.
7. Visualize the results using a confusion matrix.

## Experimental Results

The trained model achieved a test accuracy of **97.00%** on 1,035 test messages.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Ham | 0.97 | 1.00 | 0.98 | 904 |
| Spam | 0.99 | 0.77 | 0.87 | 131 |
| Macro Average | 0.98 | 0.88 | 0.93 | 1035 |
| Weighted Average | 0.97 | 0.97 | 
