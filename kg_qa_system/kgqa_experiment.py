import torch
import spacy
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from transformers import T5Tokenizer, T5ForConditionalGeneration
from torch.utils.data import DataLoader, Dataset
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
import numpy as np

# 下载nltk的punkt
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ==========================================
# 第一部分：数据准备与理解 (模拟 Wikidata 电影领域子图)
# ==========================================
print("=== 1. 数据准备 ===")
# 模拟知识图谱三元组 (Head, Relation, Tail)
kg_triples = [
    ("Inception", "director", "Christopher_Nolan"),
    ("Inception", "genre", "Sci-Fi"),
    ("Interstellar", "director", "Christopher_Nolan"),
    ("Titanic", "director", "James_Cameron"),
    ("Titanic", "actor", "Leonardo_DiCaprio"),
    ("Inception", "actor", "Leonardo_DiCaprio"),
    ("The_Matrix", "director", "Lana_Wachowski"),
]

# 模拟问答数据集 QA Pairs
qa_data = [
    {"question": "Who directed Inception?", "entity": "Inception", "relation": "director", "answer": "Christopher Nolan directed Inception."},
    {"question": "What is the genre of Inception?", "entity": "Inception", "relation": "genre", "answer": "The genre of Inception is Sci-Fi."},
    {"question": "Who acted in Titanic?", "entity": "Titanic", "relation": "actor", "answer": "Leonardo DiCaprio acted in Titanic."},
    {"question": "Who is the director of The Matrix?", "entity": "The_Matrix", "relation": "director", "answer": "Lana Wachowski directed The Matrix."}
]

# 测试集
test_qa_data = [
    {"question": "Who directed Interstellar?", "entity": "Interstellar", "relation": "director", "answer": "Christopher Nolan directed Interstellar."}
]

# ==========================================
# 第二部分：知识图谱处理与向量化 (使用 PyKEEN 训练 TransE)
# ==========================================
print("\n=== 2. 知识图谱嵌入 (TransE) ===")
# 将三元组转换为 PyKEEN 格式
triples_array = np.array(kg_triples)
tf = TriplesFactory.from_labeled_triples(triples_array)

# 训练 TransE 模型
result = pipeline(
    training=tf,
    testing=tf,
    model='TransE',
    training_kwargs=dict(num_epochs=50), # 演示用，设为50 epoch
    random_seed=42,
    device='cpu'
)

model = result.model
entity_mapping = tf.entity_to_id
relation_mapping = tf.relation_to_id

# 获取嵌入向量 (作为后续语义匹配的依据)
entity_embeddings = model.entity_representations[0](indices=None).detach().numpy()
relation_embeddings = model.relation_representations[0](indices=None).detach().numpy()

# ==========================================
# 第三部分：方法一 (管道式 Pipeline KGQA)
# ==========================================
print("\n=== 3. 管道式模型 (Pipeline) ===")
nlp = spacy.load("en_core_web_sm")

class PipelineKGQA:
    def __init__(self, triples, ent_map, rel_map, ent_emb, rel_emb):
        self.triples = triples
        self.rel_map = rel_map
        self.rel_emb = rel_emb
        self.relations = list(rel_map.keys())
        
    def ner_and_linking(self, question):
        # 简单NER模拟：通过词法分析提取名词，并匹配KG实体
        doc = nlp(question)
        entities = [chunk.text for chunk in doc.noun_chunks]
        for ent in entities:
            ent_fmt = ent.replace(" ", "_")
            if any(ent_fmt == t[0] for t in self.triples):
                return ent_fmt
        return None

    def relation_detection(self, question):
        # 使用简单的词汇重叠或嵌入相似度进行关系检测
        question_lower = question.lower()
        best_rel = None
        for rel in self.relations:
            if rel in question_lower:
                best_rel = rel
                break
        return best_rel

    def kg_query(self, head, relation):
        # 知识图谱查询
        for h, r, t in self.triples:
            if h == head and r == relation:
                return t
        return "Unknown"

    def generate_answer(self, head, relation, tail):
        # 模板生成
        head = head.replace("_", " ")
        tail = tail.replace("_", " ")
        if relation == "director":
            return f"{tail} directed {head}."
        elif relation == "actor":
            return f"{tail} acted in {head}."
        elif relation == "genre":
            return f"The genre of {head} is {tail}."
        return f"The {relation} of {head} is {tail}."

    def ask(self, question):
        head = self.ner_and_linking(question)
        rel = self.relation_detection(question)
        if not head or not rel:
            return "I don't understand the question."
        tail = self.kg_query(head, rel)
        if tail == "Unknown":
            return "I don't know the answer."
        return self.generate_answer(head, rel, tail)

pipeline_model = PipelineKGQA(kg_triples, entity_mapping, relation_mapping, entity_embeddings, relation_embeddings)

# ==========================================
# 第四部分：方法二 (端到端基于 Transformer 的生成)
# ==========================================
print("\n=== 4. 端到端模型 (End-to-End T5) ===")

class QADataset(Dataset):
    def __init__(self, data, kg, tokenizer, max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
        # 将知识图谱扁平化为字符串作为上下文 (Context)
        self.kg_context = " | ".join([f"{h} {r} {t}" for h, r, t in kg])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        # 输入格式: "question: [Q] context: [KG Context]"
        input_text = f"question: {item['question']} context: {self.kg_context}"
        target_text = item['answer']

        inputs = self.tokenizer(input_text, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")
        targets = self.tokenizer(target_text, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")

        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "labels": targets.input_ids.squeeze()
        }

tokenizer = T5Tokenizer.from_pretrained("t5-small")
t5_model = T5ForConditionalGeneration.from_pretrained("t5-small")

# 准备训练数据
train_dataset = QADataset(qa_data, kg_triples, tokenizer)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

# 简单微调训练 (Fine-tuning)
optimizer = torch.optim.Adam(t5_model.parameters(), lr=5e-4)
t5_model.train()
print("开始微调 T5 模型 (5 个 Epoch)...")
for epoch in range(5):
    total_loss = 0
    for batch in train_loader:
        optimizer.zero_grad()
        loss = t5_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"]
        ).loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/5 - Loss: {total_loss/len(train_loader):.4f}")

def e2e_ask(question):
    t5_model.eval()
    kg_context = " | ".join([f"{h} {r} {t}" for h, r, t in kg_triples])
    input_text = f"question: {question} context: {kg_context}"
    inputs = tokenizer(input_text, return_tensors="pt")
    
    with torch.no_grad():
        outputs = t5_model.generate(inputs.input_ids, max_length=50)
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ==========================================
# 第五部分：评估与对比 (BLEU, ROUGE)
# ==========================================
print("\n=== 5. 评估与分析 ===")

def evaluate_system(qa_list, model_func, name):
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    bleu_scores = []
    rouge_scores = []
    
    print(f"\n--- {name} 评估结果 ---")
    for item in qa_list:
        question = item['question']
        ref = item['answer']
        pred = model_func(question)
        
        # BLEU
        ref_tokens = nltk.word_tokenize(ref.lower())
        pred_tokens = nltk.word_tokenize(pred.lower())
        cc = SmoothingFunction()
        bleu = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=cc.method1)
        bleu_scores.append(bleu)
        
        # ROUGE
        rouge = scorer.score(ref, pred)['rougeL'].fmeasure
        rouge_scores.append(rouge)
        
        print(f"Q: {question}")
        print(f"Ref: {ref}")
        print(f"Pred: {pred}")
        print(f"BLEU: {bleu:.4f} | ROUGE-L: {rouge:.4f}\n")
        
    print(f"{name} 平均 BLEU: {np.mean(bleu_scores):.4f}")
    print(f"{name} 平均 ROUGE-L: {np.mean(rouge_scores):.4f}")

# 运行评估
evaluate_system(test_qa_data, pipeline_model.ask, "Pipeline 方法")
evaluate_system(test_qa_data, e2e_ask, "End-to-End 方法 (T5)")