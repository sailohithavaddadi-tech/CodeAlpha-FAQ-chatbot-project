from flask import Flask, render_template, request, jsonify
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

with open('faq_data.json', 'r') as file:
    faq_data = json.load(file)

questions = [item['question'] for item in faq_data]
answers = [item['answer'] for item in faq_data]

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

def get_best_answer(user_question):
    user_vector = vectorizer.transform([user_question])
    similarity = cosine_similarity(user_vector, question_vectors)
    best_match = similarity.argmax()

    if similarity[0][best_match] > 0.2:
        return answers[best_match]
    return "Sorry, I couldn't find a suitable answer."

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json['message']
    response = get_best_answer(user_message)
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(debug=True)
