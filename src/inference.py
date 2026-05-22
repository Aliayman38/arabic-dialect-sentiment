import torch
from transformers import AutoTokenizer
from training.train import MultiTaskArabicModel, DIALECT_LABELS, SENTIMENT_LABELS

class DialectSentimentPredictor:
    def __init__(self, model_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        self.model = MultiTaskArabicModel(
            base_model="aubmindlab/bert-base-arabertv02-twitter",
            n_dialects=len(DIALECT_LABELS),
            n_sentiments=len(SENTIMENT_LABELS)
        )
        
        state_dict = torch.load(f"{model_path}/model.pt", map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=128
        )
        inputs = {key: val.to(self.device) for key, val in inputs.items()}
        
        with torch.no_grad():
            dialect_logits = self.model(**inputs, task="dialect")
            sentiment_logits = self.model(**inputs, task="sentiment")
            
        dialect_idx = dialect_logits.argmax(dim=-1).item()
        sentiment_idx = sentiment_logits.argmax(dim=-1).item()
        
        return {
            "text": text,
            "dialect": DIALECT_LABELS[dialect_idx],
            "sentiment": SENTIMENT_LABELS[sentiment_idx]
        }

if __name__ == "__main__":
    predictor = DialectSentimentPredictor("../models/multitask_v2")
    
    test_texts = [
        "يا زلمة الجو اليوم بجنن",
        "المشروع ده سيء جدا ومش شغال"
    ]
    
    for t in test_texts:
        result = predictor.predict(t)
        print(result)