## Approach
This project follows an end-to-end NLP workflow:
1. **Data Ingestion:** Loaded the `GonzaloA/fake_news` dataset via the HuggingFace `datasets` library.
2. **Preprocessing:** Concatenated article titles and main text using a `[SEP]` token to provide the model with maximum context. 
3. **Tokenization:** Utilized `BertTokenizer` to convert text into PyTorch tensors, applying padding and truncation with a max sequence length of 128 to optimize memory.
4. **Data Splitting:** Created an 80/20 train-validation split (24,353 training samples).
5. **Deployment:** Built and launched an interactive web interface using **Gradio** for real-time text classification.

## Model Used
* **Architecture:** `bert-base-uncased` (Bidirectional Encoder Representations from Transformers).
* **Frameworks:** HuggingFace `transformers`, PyTorch, and `scikit-learn`.

## Metrics
The model achieved exceptional performance after 2 epochs of fine-tuning:
* **Validation Accuracy:** 98.7%
* **F1-Score:** 0.99
* **Precision:** 0.98 (Real), 0.99 (Fake)
* **Recall:** 0.99 (Real), 0.98 (Fake)
* **Total Errors:** Only 63 misclassifications out of 4,871 validation samples.

## Improvements & Error Analysis
A manual review of the misclassifications revealed that the model occasionally struggles with extremely short or context-lacking sequences. To address stability and improve convergence, the **learning rate was tuned to `2e-5`**.

## Key Learnings
* Gained practical experience implementing custom PyTorch `Dataset` classes and utilizing the HuggingFace `Trainer` API.
* Learned the importance of error analysis in identifying data-centric blind spots (like missing titles).
* Successfully bridged the gap between model training and deployment by creating a live Gradio inference interface.
