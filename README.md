# SMS Spam Classification
An educational NLP prototype using TF-IDF and Multinomial Naive Bayes to classify SMS messages as ham or spam.

## Run
```bash
pip install -r requirements.txt
python main.py
```
The script downloads the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), removes duplicate messages, performs a stratified 80:20 split, and fits a text classification pipeline on training data only. It produces a classification report and confusion matrix. Internet access is required. Results should be recorded after execution; this is not a production spam filter.
