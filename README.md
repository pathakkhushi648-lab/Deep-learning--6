# Deep Learning PR 6 – Opening the Transformer: Attention, Encoder, Decoder and Inference with Pretrained Models

A Deep Learning practical project focused on understanding Transformer architecture, attention mechanisms, encoder and decoder models, and text-generation inference using pretrained Hugging Face models.

This project combines theoretical explanations with hands-on implementations using **NumPy**, **PyTorch**, and **Hugging Face Transformers**. It explores how Transformer models process text, calculate attention, use positional information, and generate outputs.

## 1. Project Overview

Transformers are deep learning architectures widely used in Natural Language Processing (NLP). Unlike traditional recurrent networks, Transformers use attention mechanisms to process relationships between tokens.

This practical explores the main building blocks of Transformer models:

- Tokenization, batching, and padding
- Scaled dot-product attention
- Multi-head attention and attention-head diversity
- Positional encoding
- Layer normalization
- Encoder-only models
- Decoder-only models and causal masking
- Encoder-decoder models and cross-attention
- Autoregressive text generation and decoding strategies
- KV-cache and inference speed

The project uses pretrained **DistilBERT**, **GPT-2**, and **T5-small** models, along with NumPy implementations of selected Transformer operations.

## 2. Project Details

| Item | Description |
|---|---|
| Subject | Deep Learning |
| Practical | PR 6 |
| Project | Opening the Transformer |
| Main topics | Attention, Encoder, Decoder and Inference |
| Domain | Natural Language Processing (NLP) |
| Frameworks | PyTorch and Hugging Face Transformers |
| Numerical library | NumPy |
| Environment | Google Colab / Jupyter Notebook |
| Notebook | `Opening_the_Transformer,_Attention,_Encoder,_Decoder_and_Inference_with_Pretrained_Models.ipynb` |

## 3. Objectives

1. Understand the Transformer architecture and its development.
2. Explore tokenization, batching, padding, and attention masks.
3. Implement scaled dot-product attention using NumPy.
4. Understand multi-head attention and attention-head diversity.
5. Implement sinusoidal positional encoding.
6. Understand learned positional embeddings.
7. Implement and compare Layer Normalization and Batch Normalization.
8. Explore the architecture and predictions of DistilBERT.
9. Understand bidirectional self-attention and masked-token prediction.
10. Implement causal masking and inspect GPT-2 attention.
11. Understand padding masks versus causal masks.
12. Explore decoder architecture and cross-attention.
13. Use T5 for encoder-decoder tasks such as translation and summarization.
14. Understand autoregressive generation and decoding strategies.
15. Explore KV-cache and its effect on inference speed.

## 4. Dataset

The notebook loads the IMDB movie-review dataset from the Hugging Face dataset repository using the official test-split Parquet file.

| Property | Details |
|---|---|
| Dataset | IMDB movie reviews |
| Source | Hugging Face `imdb` dataset |
| Split used | Test split |
| File format | Parquet |
| Sample used in notebook | 200 reviews |
| Sampling method | Random sample |
| Random state | 42 |
| Main fields | Review text and sentiment label |

The notebook selects 200 reviews from the test split using a fixed random state for reproducibility. The sample is used for exploring pretrained sentiment analysis.

Dataset reference: [IMDB dataset on Hugging Face](https://huggingface.co/datasets/imdb)

## 5. Technology Stack

| Technology / Library | Purpose in the project |
|---|---|
| Python | Main programming language |
| PyTorch (`torch`) | Tensor operations, model loading, and deep learning computations |
| Hugging Face Transformers | Loading pretrained Transformer models, tokenizers, and pipelines |
| Hugging Face Datasets | Dataset access and dataset workflows |
| NumPy | Numerical calculations and implementing attention and positional encoding from scratch |
| Pandas | Loading, sampling, and exploring tabular review data |
| Matplotlib | Visualizing attention, positional encoding, and experimental outputs |
| Seaborn | Attention heatmaps and statistical visualizations |
| SentencePiece | Tokenization support required by T5 tokenizer workflows |
| Google Colab / Jupyter | Notebook execution environment |

## 6. Project Workflow

```mermaid
flowchart TD
    A[Load Python Libraries] --> B[Load IMDB Review Sample]
    B --> C[Pretrained Sentiment Pipeline]
    C --> D[Transformer Introduction]
    D --> E[Tokenization, Batching and Padding]
    E --> F[Model Anatomy]
    F --> G[Scaled Dot-Product Attention]
    G --> H[Multi-Head Attention]
    H --> I[Positional Encoding]
    I --> J[Layer Normalization]
    J --> K[Encoder: DistilBERT]
    K --> L[Bidirectional Attention and Masked Prediction]
    L --> M[Causal Masking and GPT-2]
    M --> N[Padding Mask vs Causal Mask]
    N --> O[Decoder and Cross-Attention]
    O --> P[T5 Encoder-Decoder]
    P --> Q[Autoregressive Generation]
    Q --> R[Decoding Strategies]
    R --> S[KV-Cache Experiment]
    S --> T[Inference Summary]
```

## 7. Transformer Introduction and Input Processing

### 7.1 What is a Transformer?

A Transformer is a neural network architecture that uses attention to learn relationships between tokens in a sequence. It is widely used for language understanding and language generation.

### 7.2 Tokenization

A tokenizer converts text into smaller units called tokens and maps those tokens to numerical IDs that a model can process.

The notebook explores:
- Token IDs
- Special tokens
- Attention masks
- Tokenizer output
- The relationship between text and model inputs

### 7.3 Batching and Padding

Batching processes multiple text inputs together. Padding makes shorter sequences the same length as longer sequences in a batch.

An attention mask identifies real tokens and padding positions so the model can distinguish between them.

### 7.4 Model Anatomy

The notebook examines the DistilBERT model configuration, including its Transformer layers, attention heads, hidden representation size, and vocabulary.

## 8. Attention Mechanisms

### 8.1 Scaled Dot-Product Attention from Scratch

Scaled dot-product attention uses three matrices:

- **Query (Q):** Represents what a token is looking for.
- **Key (K):** Represents what a token offers for matching.
- **Value (V):** Contains the information that is combined.

The attention calculation is:

\[
Attention(Q,K,V)=softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

The notebook implements this operation using NumPy and visualizes attention weights.

### 8.2 Multi-Head Attention

Multi-head attention uses multiple attention heads to learn different relationships between tokens. Each head performs attention in a separate representation subspace, and the outputs are combined.

### 8.3 Attention-Head Diversity

The notebook explores attention-head diversity using attention distributions and entropy.

- Lower entropy indicates attention concentrated on fewer tokens.
- Higher entropy indicates attention distributed across more tokens.

## 9. Positional Encoding

Transformers need positional information because self-attention alone does not inherently represent token order.

### 9.1 Sinusoidal Positional Encoding

The notebook implements sinusoidal positional encoding using NumPy. It uses sine and cosine functions at different frequencies to represent token positions.

### 9.2 Learned Positional Embeddings

Learned positional embeddings are trainable vectors associated with sequence positions. The notebook compares learned positional representations with sinusoidal encoding.

## 10. Layer Normalization

Layer Normalization helps stabilize the values flowing through Transformer layers.

The practical includes:
- A LayerNorm implementation
- Comparison with PyTorch LayerNorm
- Comparison between LayerNorm and BatchNorm
- Visual inspection of normalized values

**LayerNorm vs BatchNorm**

| LayerNorm | BatchNorm |
|---|---|
| Normalizes across features for each sample/token | Normalizes using batch statistics |
| Does not depend on batch size in the same way | Depends on batch statistics |
| Commonly used in Transformer architectures | Commonly used in many CNN architectures |

## 11. Encoder Architecture – DistilBERT

DistilBERT is an encoder-only Transformer model. The notebook loads the pretrained model:

```text
distilbert-base-uncased
```

The practical examines:
- Encoder architecture
- Transformer encoder layers
- Multi-head self-attention
- Residual connections
- Layer normalization
- Feed-forward network
- Contextual token representations

### 11.1 Sentiment Analysis

The notebook uses the pretrained model:

```text
distilbert-base-uncased-finetuned-sst-2-english
```

This model classifies text into positive or negative sentiment labels through a Hugging Face pipeline and direct model usage.

### 11.2 Fill-Mask Prediction

The notebook explores masked-token prediction and how an encoder can use context on both sides of a masked token.

## 12. Decoder Architecture and Causal Masking

### 12.1 Causal Self-Attention from Scratch

Causal masking prevents a decoder token from attending to future tokens. This allows a language model to generate text one token at a time without using future information.

The notebook implements causal masking with NumPy and visualizes the resulting attention pattern.

### 12.2 GPT-2 Causal Attention

The notebook inspects causal attention from the pretrained GPT-2 model:

```text
gpt2
```

It explores attention weights and how the decoder uses previous tokens to predict the next token.

### 12.3 Padding Mask vs Causal Mask

| Padding Mask | Causal Mask |
|---|---|
| Prevents attention to padding tokens | Prevents attention to future tokens |
| Used to handle different sequence lengths | Used for autoregressive generation |
| Helps ignore artificial padding positions | Preserves left-to-right generation |

## 13. Cross-Attention and Encoder-Decoder Architecture

### 13.1 Cross-Attention

Cross-attention connects the encoder and decoder. The decoder uses information from the encoder output to generate its next tokens.

In cross-attention:
- Queries come from the decoder.
- Keys and values come from the encoder output.

### 13.2 T5 Encoder-Decoder Model

The notebook uses the pretrained model:

```text
t5-small
```

T5 is an encoder-decoder Transformer. The encoder processes the input, while the decoder generates output tokens using encoder information and previously generated tokens.

The notebook explores T5 workflows including:
- Translation
- Summarization
- Encoder-decoder processing
- Cross-attention concepts

## 14. Inference and Text Generation

### 14.1 Autoregressive Generation

Autoregressive generation predicts one token at a time. The newly generated token is added to the sequence and used to predict the next token.

### 14.2 Manual Greedy Decoding

Greedy decoding selects the token with the highest probability at every generation step.

### 14.3 Decoding Strategies

The notebook compares several generation strategies using GPT-2:

| Strategy | Description |
|---|---|
| Greedy decoding | Selects the highest-probability next token |
| Beam search | Keeps multiple candidate sequences during generation |
| Temperature sampling | Adjusts the sharpness of the probability distribution |
| Top-k sampling | Samples from the k most likely next tokens |
| Top-p sampling | Samples from the smallest group of tokens whose cumulative probability reaches p |

Different decoding strategies can produce different outputs from the same prompt.

### 14.4 KV-Cache Speed-up

The notebook compares GPT-2 generation with caching enabled and disabled.

KV-cache stores previously calculated key and value representations so they do not need to be recomputed at every generation step.

The notebook measures generation time for:
- `use_cache=True`
- `use_cache=False`

Use the actual notebook output when describing the measured speed difference.

## 15. Pretrained Models Used

| Model | Model type | Purpose |
|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | Sentiment analysis |
| `distilbert-base-uncased` | Encoder-only | Token representations and encoder exploration |
| `gpt2` | Decoder-only | Causal attention and autoregressive text generation |
| `t5-small` | Encoder-decoder | Translation and summarization |

These are pretrained model checkpoints loaded through the Hugging Face Transformers library.

## 16. How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/DL-PR6-Transformer-Practical.git
```

### Step 2: Open the project folder

```bash
cd DL-PR6-Transformer-Practical
```

### Step 3: Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS / Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

For GPU-enabled PyTorch, install the build that matches your system by following the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### Step 5: Open the notebook

Open the project notebook in Google Colab or Jupyter Notebook.

### Step 6: Run all cells

Run the notebook cells in order. The notebook downloads the required pretrained checkpoints from Hugging Face when they are first loaded. An internet connection is required for those downloads.

## 17. Repository Structure

```text
DL-PR6-Transformer-Practical/
│
├── Opening_the_Transformer_Attention_Encoder_Decoder_and_Inference.ipynb
├── README.md
├── requirements.txt
├── .gitignore
│
└── images/
    └── README.md
```

The notebook filename in the repository can be shortened for convenience. Update the README filename if you rename the notebook.

Add exported visualizations to the `images/` folder if you want to display them in the GitHub README. Upload only images generated by your actual notebook.

## 18. Results and Observations

Use this section to document observations from the notebook outputs.

| Experiment | Observation to record |
|---|---|
| Sentiment pipeline | Record example labels and scores |
| Scaled dot-product attention | Describe the attention-weight pattern |
| Multi-head attention | Record differences between heads |
| Positional encoding | Describe the positional patterns |
| LayerNorm comparison | Record comparison with PyTorch output |
| DistilBERT | Record encoder and masked-token observations |
| GPT-2 causal attention | Describe the causal attention pattern |
| T5 tasks | Record translation and summarization examples |
| Decoding strategies | Compare generated text outputs |
| KV-cache | Record measured generation times with and without cache |

Do not add estimated performance values. Copy numerical results from your own completed notebook run.

## 19. Key Learnings

- Understanding the Transformer architecture.
- Learning how tokenization, batching, padding, and attention masks work.
- Implementing scaled dot-product attention using NumPy.
- Understanding multi-head attention and attention entropy.
- Learning sinusoidal and learned positional embeddings.
- Understanding Layer Normalization.
- Exploring encoder-only, decoder-only, and encoder-decoder models.
- Understanding bidirectional and causal attention.
- Learning how cross-attention connects encoders and decoders.
- Comparing text-generation decoding strategies.
- Understanding how KV-cache can reduce repeated computation during inference.

## 20. Limitations

- Experiments use a limited sample of 200 IMDB test reviews for the dataset exploration in the notebook.
- Pretrained model outputs depend on the model checkpoint and input text.
- Generation examples are demonstrations and do not represent a full model training exercise.
- Inference timings depend on hardware, runtime load, and model execution conditions.
- The notebook focuses on selected Transformer concepts and pretrained model demonstrations rather than training a Transformer from scratch.

## 21. Future Improvements

- Test the sentiment pipeline on a larger and more varied review sample.
- Compare additional pretrained encoder models.
- Explore more attention visualizations and interpretability methods.
- Compare more decoding configurations using consistent prompts.
- Repeat KV-cache timing experiments and report averages.
- Explore additional encoder-decoder tasks.
- Add a small interactive interface for text classification and generation.

---

## Author

**Swarna Pathak**

Deep Learning PR 6

**Project:** Opening the Transformer – Attention, Encoder, Decoder and Inference with Pretrained Models

**GitHub:** Add your repository link here
