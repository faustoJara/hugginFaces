from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
import numpy as np

# ==========================================
# ZONA DE CONFIGURACIÓN (¡Cámbialo para tus 5 pruebas!)
# ==========================================
ARCHIVO_DATASET = "dataset_3_desequilibrado.csv"    # Cambia entre los 3 datasets
LEARNING_RATE = 5e-5                          # Prueba con: 1e-5, 2e-5, 5e-5
EPOCHS = 3                                    # Prueba con: 1, 3, 5
BATCH_SIZE = 8                                # Prueba con: 8, 16
WEIGHT_DECAY = 0.01                           # Prueba con: 0.0, 0.01
# ==========================================

print(f"Cargando {ARCHIVO_DATASET}...")
dataset = load_dataset('csv', data_files={'train': ARCHIVO_DATASET})
dataset = dataset['train'].train_test_split(test_size=0.2, seed=42)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

# Cargamos métricas: Accuracy y F1 para análisis profundo
metric_acc = evaluate.load("accuracy")
metric_f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = metric_acc.compute(predictions=predictions, references=labels)["accuracy"]
    f1 = metric_f1.compute(predictions=predictions, references=labels, average="weighted")["f1"]
    return {"accuracy": acc, "f1": f1}

training_args = TrainingArguments(
    output_dir="./resultados_guarderias",
    evaluation_strategy="epoch",
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    num_train_epochs=EPOCHS,
    weight_decay=WEIGHT_DECAY
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    compute_metrics=compute_metrics,
)

print("\n--- INICIANDO ENTRENAMIENTO ---")
trainer.train()

print("\n--- EVALUACIÓN FINAL ---")
resultados = trainer.evaluate()
print(f"Resultados para {ARCHIVO_DATASET} | LR: {LEARNING_RATE} | Epochs: {EPOCHS} | Batch: {BATCH_SIZE} | WD: {WEIGHT_DECAY}")
print(f"Accuracy: {resultados['eval_accuracy']:.4f}")
print(f"F1 Score: {resultados['eval_f1']:.4f}")