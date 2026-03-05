
# Automatic Ticket Classification + Gemini Reply

import pandas as pd
import numpy as np
import re
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from google import genai

# Load dataset
dataset = load_dataset("Tobi-Bueck/customer-support-tickets")
data = dataset["train"].to_pandas()
data = data[["body","queue"]]
data.dropna(inplace=True)

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]','',text)
    return text

data["clean_body"] = data["body"].apply(clean_text)

# Tokenization
max_words = 10000
max_len = 100

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(data["clean_body"])

sequences = tokenizer.texts_to_sequences(data["clean_body"])
X = pad_sequences(sequences,maxlen=max_len)

# Encode labels
le = LabelEncoder()
y = le.fit_transform(data["queue"])

# Train test split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Model
model = Sequential()
model.add(Embedding(max_words,128,input_length=max_len))
model.add(LSTM(128))
model.add(Dense(len(le.classes_),activation="softmax"))

model.compile(loss="sparse_categorical_crossentropy",optimizer="adam",metrics=["accuracy"])

model.fit(X_train,y_train,epochs=5,batch_size=32,validation_split=0.1)

# Evaluate
pred = model.predict(X_test)
pred_labels = np.argmax(pred,axis=1)
print(classification_report(y_test,pred_labels))

# Prediction
def predict_ticket(ticket):
    ticket = clean_text(ticket)
    seq = tokenizer.texts_to_sequences([ticket])
    padded = pad_sequences(seq,maxlen=max_len)
    pred = model.predict(padded)
    label = le.inverse_transform([np.argmax(pred)])
    return label[0]

# Gemini API
client = genai.Client(api_key="AIzaSyAiNcplTHHkZFUUkmLnUQWRkEx7ApVNs7w")

def generate_reply(ticket, queue):

    prompt = f"""
    Customer Ticket:
    {ticket}

    Department:
    {queue}

    Write a polite customer support reply acknowledging the issue.
    """

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return response.text

# Test
ticket = "I cannot login to my account"

queue = predict_ticket(ticket)
reply = generate_reply(ticket, queue)

print("Predicted Queue:", queue)
print("Reply:", reply)
