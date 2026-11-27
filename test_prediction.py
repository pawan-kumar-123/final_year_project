import joblib
from transformers import pipeline

def main():
    print("=====================================================")
    print("🎭 StreamMood - Live Model Prediction Test")
    print("=====================================================\n")

    # 1. Load Models
    print("Loading Baseline (TF-IDF) model...")
    baseline_model = joblib.load('models/baseline_tfidf_logreg.joblib')
    
    print("Loading Fine-Tuned DistilBERT model...")
    distilbert_pipeline = pipeline(
        "sentiment-analysis", 
        model="models/distilbert_sentiment",
        tokenizer="models/distilbert_sentiment"
    )

    # 2. Test Sentences
    test_sentences = [
        "This rocket launch is absolutely incredible, I love it!",
        " 😫😫😫😭",
        "The countdown is happening now.",
        "OMG that explosion was insane!!! 🔥🚀" 
        "Your work isn't good enough,"
    ]

    # Dictionary to map numbers (from baseline) back to words
    label_map = {0: 'NEGATIVE', 1: 'NEUTRAL', 2: 'POSITIVE'}

    print("\n--- Running Predictions ---\n")

    for text in test_sentences:
        print(f"📝 Message: '{text}'")
        
        # Baseline Prediction
        # We get the number, then look it up in the dictionary
        baseline_pred_num = baseline_model.predict([text])[0]
        baseline_pred_text = label_map.get(baseline_pred_num, "UNKNOWN")
        print(f"   🔹 Baseline (TF-IDF) predicts: {baseline_pred_text}")

        # DistilBERT Prediction
        bert_result = distilbert_pipeline(text)[0]
        bert_label = bert_result['label'].upper()
        bert_score = bert_result['score'] * 100
        print(f"   🧠 DistilBERT predicts:      {bert_label} ({bert_score:.2f}% confidence)")
        
        print("-" * 50)

    print("\n✅ Both models are loaded and working perfectly!")

if __name__ == "__main__":
    main()