import numpy as np
import torch
from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1: 数据预处理与领域划分
# ==========================================
print(">>> Loading dataset(IMDB作为源领域, Yelp作为目标领域)...")
# 为加快速度, 采用降采样
source_dataset = load_dataset("imdb")
target_dataset = load_dataset("yelp_polarity")

# 源领域(电影): 抽取5000条作为训练集
source_train = pd.DataFrame(source_dataset['train']).sample(5000, random_state=42)
# 目标领域(餐厅): 抽取500条用于自适应fine-tuning(模拟目标领域数据稀缺), 1000条用于测试
target_train_full = pd.DataFrame(target_dataset['train'])
target_train_small = target_train_full.sample(500, random_state=42)
target_test = pd.DataFrame(target_dataset['test']).sample(1000, random_state=42)

# 查看情感分布(实验要求4.1)
def plot_distribution(df, title, filename):
    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df)
    plt.title(title)
    plt.xticks([0, 1], ['Negative', 'Positive'])
    plt.savefig(filename)
    plt.close()

plot_distribution(source_train, "Source Domain (IMDB) Sentiment Distribution", "source_dist.png")
plot_distribution(target_test, "Target Domain (Yelp) Sentiment Distribution", "target_dist.png")
print(">>> 数据分布图已保存为 source_dist.png 和 target_dist.png")

# ==========================================
# 2: 基线模型(TF-IDF + SVM)
# ==========================================
print("\n>>> Training base model(SVM)...")
# 文本向量化
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_source_train = vectorizer.fit_transform(source_train['text'])
X_target_test = vectorizer.transform(target_test['text'])

y_source_train = source_train['label']
y_target_test = target_test['label']

# 在源领域训练
svm_model = LinearSVC(random_state=42)
svm_model.fit(X_source_train, y_source_train)

# 在目标领域测试
svm_preds = svm_model.predict(X_target_test)
print("---base model(trained on IMDB)在Yelp上的表现---")
print(classification_report(y_target_test, svm_preds, target_names=['Negative', 'Positive']))

# ==========================================
# 3: 领域自适应模型(BERT fine-tuning)
# ==========================================
print("\n>>> 准备BERT模型与数据...")
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 转换数据格式供Transformers使用
from datasets import Dataset
ds_source_train = Dataset.from_pandas(source_train)
ds_target_train = Dataset.from_pandas(target_train_small)
ds_target_test = Dataset.from_pandas(target_test)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

tokenized_source_train = ds_source_train.map(tokenize_function, batched=True)
tokenized_target_train = ds_target_train.map(tokenize_function, batched=True)
tokenized_target_test = ds_target_test.map(tokenize_function, batched=True)

# 加载预训练模型
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# ---阶段A: 在源领域(IMDB)训练---
print("\n>>> 阶段A: BERT在源领域(IMDB)训练...")
training_args_source = TrainingArguments(
    output_dir="./result_source",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    logging_steps=100,
    save_strategy="no",
    report_to="none"
)

trainer_source = Trainer(
    model=model,
    args=training_args_source,
    train_dataset=tokenized_source_train,
)
trainer_source.train()

# 测试源领域模型直接在目标领域的效果(Zero-shot)
print("\n>>> 评估: 源领域BERT模型在Yelp上的跨领域表现(Zero-shot)...")
predictions_zero_shot = trainer_source.predict(tokenized_target_test)
preds_zs = np.argmax(predictions_zero_shot.predictions, axis=1)
print(classification_report(y_target_test, preds_zs, target_names=['Negative', 'Positive']))

# ---阶段B: 在目标领域(Yelp)进行自适应微调---
print("\n>>> 阶段B: BERT在目标领域(Yelp)少量数据上自适应微调...")
training_args_target = TrainingArguments(
    output_dir="./result_target",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    logging_steps=10,
    save_strategy="no",
    report_to="none"
)

trainer_target = Trainer(
    model=model,
    args=training_args_target,
    train_dataset=tokenized_target_train,
)
trainer_target.train()

# 测试自适应后的模型在目标领域的效果
print("\n>>> 评估: 领域自适应后的BERT模型在Yelp上的表现...")
predictions_adapt = trainer_target.predict(tokenized_target_test)
preds_adapt = np.argmax(predictions_adapt.predictions, axis=1)
print(classification_report(y_target_test, preds_adapt, target_names=["Negative", "Positive"]))

# ==========================================
# 4: 结果分析与可视化
# ==========================================
def plot_cm(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Negative', 'Positive'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title(title)
    plt.savefig(filename)
    plt.close()

plot_cm(y_target_test, svm_preds, "Baseline (SVM) Confusion Matrix", "cm_svm.png")
plot_cm(y_target_test, preds_zs, "BERT (Zero-shot) Confusion Matrix", "cm_bert_zs.png")
plot_cm(y_target_test, preds_adapt, "BERT (Adapt) Confusion Matrix", "cm_bert_adapt,png")
print("\n>>> 混淆矩阵图已保存为 cm_svm.png, cm_bert_zs.png, cm_bert_adapt.png")