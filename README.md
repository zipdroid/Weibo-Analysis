# Weibo-Analysis
Fine-tunes a Qwen model to perform multiclass sentiment analysis on Weibo posts in Chinese. This was my first time using the Hugging Face Transformers library by myself, and the purpose of this was mostly to play around with it.  

The dataset used was: [https://huggingface.co/datasets/souljoy/COVID-19_weibo_emotion
](url)  

Link to model: [https://huggingface.co/datasets/souljoy/COVID-19_weibo_emotion](url)  
## Training setup
Model: Qwen2.5-0.5B  

Learning rate: 2e-5  

Batch size: 8, across two gradient accumulation steps  

Epochs: 3  

Max length: 128  

GPU: T4  

## Performance
#### The model
Accuracy: 0.786  

Macro-F1: 0.6465  

#### Majority-class baseline
Accuracy: 0.4926  

Macro-F1: 0.1100  

#### TF-IDF baseline
Accuracy: 0.725  

Macro-F1: 0.5067  

## Usage

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="fwheel/my-chinese-emotion-qwen",
)

print(classifier("继续加油！"))
```

The pipeline returns a list with the predicted label and its confidence score, for example `[{'label': 'happy', 'score': 0.97}]`. The labels are `neutral`, `happy`, `angry`, `sad`, `fear` and `surprise`.
