import tkinter as tk
from tkinter import scrolledtext, messagebox
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# -------------------------------
# Load Dataset
# -------------------------------
raw_mail_data = pd.read_csv("/Users/shubhamgusain/spam_mail_predictor/mail_data.csv")

# Replace missing values
mail_data = raw_mail_data.fillna("")

# Convert labels to numeric
mail_data["Category"] = mail_data["Category"].astype(str).str.strip().str.lower()

mail_data["Category"] = mail_data["Category"].map({
    "spam": 0,
    "ham": 1
})

# Remove rows with invalid labels (if any)
mail_data = mail_data.dropna(subset=["Category"])

mail_data["Category"] = mail_data["Category"].astype(int)

# Features and Labels
X = mail_data["Message"]
y = mail_data["Category"]

# -------------------------------
# Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=3
)

# -------------------------------
# TF-IDF Vectorizer
# -------------------------------
vectorizer = TfidfVectorizer(
    min_df=1,
    stop_words="english",
    lowercase=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# -------------------------------
# Train Model
# -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

accuracy = model.score(X_test_tfidf, y_test)
print(f"Model Accuracy: {accuracy:.2%}")

# -------------------------------
# GUI Functions
# -------------------------------
def classify_email():
    input_mail = email_text.get("1.0", tk.END).strip()

    if input_mail == "":
        messagebox.showwarning("Warning", "Please enter an email.")
        return

    input_features = vectorizer.transform([input_mail])

    prediction = model.predict(input_features)[0]

    if prediction == 0:
        result_label.config(
            text="The mail is classified as: SPAM",
            fg="red"
        )
    else:
        result_label.config(
            text="The mail is classified as: HAM",
            fg="green"
        )

    display_summary(input_mail)


def display_summary(email_content):
    summary_text.delete("1.0", tk.END)

    lines = email_content.split("\n")

    summary = "\n".join(lines[:5])

    summary_text.insert(tk.END, summary)


def clear_fields():
    email_text.delete("1.0", tk.END)
    summary_text.delete("1.0", tk.END)
    result_label.config(text="")


# -------------------------------
# GUI
# -------------------------------
window = tk.Tk()
window.title("Email Spam Classifier")
window.geometry("850x600")

email_entry_label = tk.Label(
    window,
    text="Enter Email:",
    font=("Helvetica", 12, "bold")
)
email_entry_label.grid(row=0, column=0, padx=10, pady=5, sticky="w")

email_text = scrolledtext.ScrolledText(
    window,
    width=90,
    height=15,
    wrap=tk.WORD,
    bg="lightyellow"
)
email_text.grid(row=1, column=0, columnspan=3, padx=10, pady=10)

classify_button = tk.Button(
    window,
    text="Classify Email",
    command=classify_email,
    width=18
)
classify_button.grid(row=2, column=0, pady=10)

clear_button = tk.Button(
    window,
    text="Clear",
    command=clear_fields,
    width=18
)
clear_button.grid(row=2, column=1, pady=10)

result_label = tk.Label(
    window,
    text="",
    font=("Helvetica", 12, "bold")
)
result_label.grid(row=2, column=2, padx=10)

summary_label = tk.Label(
    window,
    text="Email Summary",
    font=("Helvetica", 12, "bold")
)
summary_label.grid(row=3, column=0, sticky="w", padx=10)

summary_text = scrolledtext.ScrolledText(
    window,
    width=90,
    height=6,
    wrap=tk.WORD,
    bg="lightyellow"
)
summary_text.grid(row=4, column=0, columnspan=3, padx=10, pady=10)

window.mainloop()