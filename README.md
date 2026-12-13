# BERT emotion classification

**Okezie Njoku** · [Portfolio](https://kezarmani.github.io/) · [Notebook](BERT_Emotion_Classification.ipynb) · [Visual summary](reports/BERT_Emotion_One_Page_Report.pdf) · [Capstone report](reports/BERT_Emotion_Capstone_Report.pdf)

How much does updating BERT’s encoder help it distinguish six emotions in short English texts? I trained the classifier first, then fine-tuned the whole network. On the same 2,000 held-out examples, the second stage correctly classified **1,868 texts**, up from **967**.

## Test results

| Checkpoint | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Frozen encoder | 48.35% | 30.58% | 26.06% | 22.83% |
| Fully fine-tuned | **93.40%** | **90.01%** | **88.60%** | **89.17%** |

![Training and validation curves](results/learning_curves.png)

I selected checkpoints by validation macro F1 to give each class equal weight. The test set contained 695 examples of joy but only 66 of surprise. The fine-tuned model recognised 45 of those 66 surprise examples, so its overall accuracy hides a weaker result for that class.

![Fine-tuned test confusion matrix](results/fine_tuned_confusion_matrix.png)

[All metrics](results/test_metrics.csv) · [Per-class results](results/fine_tuned_classification_report.csv) · [Run settings](results/run_config.json)

## Architecture and training

```mermaid
flowchart TD
 A[English text] --> B[WordPiece tokenisation]
 B --> C[BERT base uncased · 12 encoder layers]
 C --> D[Pooled CLS representation · 768 features]
 D --> E[Dropout and linear classifier]
 E --> F[Six logits]
```

I used the [DAIR.AI Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion) with its predefined 16,000 training, 2,000 validation and 2,000 test examples. Each text has one label among sadness, joy, love, anger, fear and surprise.

1. Tokenise up to 128 tokens and pad dynamically within batches of eight.
2. Freeze the encoder and train the classifier for two epochs at 0.001.
3. Restore the best frozen checkpoint and fine-tune the full network for three epochs at 0.00002.
4. Evaluate both selected checkpoints on the test split.

## Run the notebook

Open [the notebook](BERT_Emotion_Classification.ipynb) in Google Colab, select a GPU runtime if available and run the cells in order. For a local environment, run the following from the repository folder.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab BERT_Emotion_Classification.ipynb
```

Internet access is needed for the dataset and pretrained model. The notebook generates checkpoints and a model export locally. This repository includes aggregate results only. The saved run used seed 42. Hardware and dependency versions may affect repeat runs.

## Limitations

The second stage received additional training and used a different learning rate, so the comparison cannot isolate the effect of unfreezing alone. Short texts can express multiple emotions, while the model predicts one dataset label. Its output cannot establish how a person actually feels.
