import random
import pickle
import json
from flask import Flask, request, jsonify
from langdetect import detect
from deep_translator import GoogleTranslator
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# تحميل النموذج والمحزز (Tokenizer)
MODEL_PATH = 'nlp.h5'
TOKENIZER_PATH = 'tokenizer.pkl'

model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, 'rb') as f:
    tokenizer = pickle.load(f)

# قاموس النصائح لكل شعور باللغتين العربية والإنجليزية
advice_dict = {
    "anger": {
        "ar": [
            "حاول التنفس بعمق والعد حتى عشرة قبل الرد على أي موقف يثير غضبك.",
            "ابتعد عن مصدر الغضب وخذ وقتًا لنفسك حتى تهدأ.",
            "مارس تمارين الاسترخاء مثل التأمل أو المشي الهادئ."
        ],
        "en": [
            "Try taking deep breaths and counting to ten before responding to any situation that makes you angry.",
            "Step away from the source of anger and take some time for yourself to calm down.",
            "Practice relaxation exercises such as meditation or a peaceful walk."
        ]
    },
    "fear": {
        "ar": [
            "تذكر أن الخوف مجرد إحساس، وواجه مخاوفك تدريجياً لبناء الثقة.",
            "تحدث مع شخص تثق به عن مخاوفك، فقد يساعدك ذلك على التغلب عليها.",
            "قم بتدوين مخاوفك على ورقة ثم ضع خطة تدريجية لمواجهتها."
        ],
        "en": [
            "Remember that fear is just a feeling, and face your fears gradually to build confidence.",
            "Talk to someone you trust about your fears; it may help you overcome them.",
            "Write down your fears on paper and create a step-by-step plan to face them."
        ]
    },
    "joy": {
        "ar": [
            "استمتع باللحظة وشارك سعادتك مع الآخرين لتعزيزها أكثر.",
            "قم بكتابة الأشياء التي تجعلك سعيدًا لتتذكرها في الأوقات الصعبة.",
            "استمع إلى الموسيقى التي تحبها أو قم بممارسة هواية ممتعة."
        ],
        "en": [
            "Enjoy the moment and share your happiness with others to amplify it.",
            "Write down the things that make you happy so you can remember them during tough times.",
            "Listen to your favorite music or engage in a hobby you enjoy."
        ]
    },
    "sadness": {
        "ar": [
            "لا بأس بالشعور بالحزن أحيانًا، تحدث مع شخص تثق به لتخفيف العبء.",
            "قم بممارسة نشاط بدني مثل المشي، فقد يساعد ذلك في تحسين مزاجك.",
            "حاول التعبير عن مشاعرك من خلال الكتابة أو الرسم."
        ],
        "en": [
            "It's okay to feel sad sometimes. Talk to someone you trust to lighten the burden.",
            "Engage in physical activity such as walking; it can help improve your mood.",
            "Try expressing your emotions through writing or drawing."
        ]
    }
}

# تابع تحليل النص والتنبؤ بالشعور
def predict_feeling(text):
    sequences = tokenizer.texts_to_sequences([text])
    x_new = pad_sequences(sequences, maxlen=50)

    predictions = model.predict([x_new, x_new])

    emotions = {0: 'anger', 1: 'fear', 2: 'joy', 3: 'sadness'}

    predicted_label = emotions[predictions.argmax()]
    return predicted_label

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # استلام البيانات من الطلب
        data = request.get_json()
        print("Received data:", data)  # ✅ تحقق من البيانات المُستقبلة

        txt = data.get("text", "").strip()
        if not txt:
            return jsonify({"error": "❌ يرجى إدخال نص قبل الإرسال"}), 400

        # اكتشاف اللغة
        original_lang = detect(txt)
        print(f"Detected language: {original_lang}")  # ✅ طباعة اللغة للكشف عن أي خطأ

        # الترجمة إلى الإنجليزية إذا كان النص ليس بالإنجليزية
        translated_txt = txt
        if original_lang != 'en':
            try:
                translated_txt = GoogleTranslator(source=original_lang, target='en').translate(txt)
                print(f"Translated text: {translated_txt}")  # ✅ طباعة النص المترجم
            except Exception as e:
                print(f"Translation Error: {e}")
                return jsonify({"error": "⚠️ فشل الترجمة، يرجى المحاولة لاحقًا."}), 500

        # توقع الشعور
        predicted_feeling = predict_feeling(translated_txt)

        # اختيار نصيحة عشوائية
        advice = random.choice(advice_dict[predicted_feeling].get(original_lang, advice_dict[predicted_feeling]["en"]))

        # إرجاع النتيجة في JSON
        response = {
            "feeling": predicted_feeling,
            "advice": advice
        }
        print("Response:", response)  # ✅ تحقق من البيانات المُرسلة للواجهة
        return jsonify(response)

    except Exception as e:
        return jsonify({"error": f"⚠️ حدث خطأ أثناء المعالجة: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True)
