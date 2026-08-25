**ChronoID** is the first **generative recommendation** framework to incorporate temporal information, providing an end-to-end workflow spanning **SID construction**, **supervised fine-tuning (SFT)**, and recommendation-oriented **reinforcement learning (RL)**. 

## 🚀 Quickstart

Use the pre-trained Industrial SIDs we provide for a quick start!
Reproduction can be achieved with just 4–8 L40S GPUs.

### 1. Create an isolated Python environment

```bash
conda create -n ChronoID python=3.11 -y
conda activate ChronoID
```

### 2. Install required packages

```bash
pip install -r requirements.txt
```

### 3. SFT

```bash
bash sft.sh
```


### 4. Run the evaluation bash

```bash
bash evaluate.sh
```

---

## 📜 Full Pipeline Walk-through

### 0. Prerequisites
- GPUs: <e.g., 4–8 × L40S 48 GB or comparable>
- Python: 3.11

### 1. Environment Setup
- **1.1 Clone the repo**
```
git clone <ANONYMIZED_REPO_URL>
cd ChronoID
```
- **1.2 Create and activate a conda env**
```
conda create -n ChronoID python=3.11 -y
conda activate ChronoID
```
- **1.3 Install dependencies**
```
pip install -r requirements.txt
```

### 2. Data Preparation

- **2.1 Download the raw dataset (Optional)**  
  Get it from the official page:
  [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), 
  [Amazon Reviews 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/), 
  [Amazon Reviews 2014](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html).
  
  The Mercari dataset is already available in `data/` (`Mercari_5.json` and `meta_Mercari.json`).
- **2.2 Filter and preprocess**
```
bash data/amazon18_data_process.sh \
     --dataset  your_dataset_type \ # e.g. Industrial
     --user_k 5 \
     --item_k 5 \
     --st_year 2017 \
     --st_month 10 \
     --ed_year 2018 \
     --ed_month 11 \
     --output_path ./data/Amazon18
```
- **2.3 Encode item text to embeddings**
```
bash rq/amazon_text2emb.sh \
     --dataset your_dataset_type \ # e.g., Industrial 
     --root your_processed_dataset_path \
     --plm_name qwen \
     --plm_checkpoint your_emb_model_path
```

### 3. SID Construction
- **3.1.1 Train RQ-VAE on the embeddings**
```
bash rq/rqvae.sh \
      --data_path xxx/data/Industrial_and_Scientific/Industrial_and_Scientific.emb-qwen-td.npy \
      --ckpt_dir ./output/Industrial_and_Scientific \
      --lr 1e-3 \
      --epochs 10000 \
      --batch_size 20480
```

- **3.1.2 Train TokenRec on the embeddings(run either RQ-VAE or TokenRec)**

First, move the embedding file to the `ChronoID/TokenRec/data` folder.
Then run the following command to start training:
```bash
python TokenRec/code/main.py --dataset=Industrial_and_Scientific --vq --train_vq --vq_model=MQ --n_token=256 --n_book=3
```

- **3.2 Generate indices**
```
python rq/generate_indices.py
```

- **3.3 Convert dataset format**
```
python convert_dataset.py \
     --dataset_name Industrial_and_Scientific \
     --data_dir /path/to/Industrial_and_Scientific \
     --output_dir /path/to/ourput_dir \

```

### 4. SFT

```
bash sft.sh \
     --base_model your_model_path \
     --output_dir your_ourput_dir \
     --sid_index_path your_.index.json_path \
     --item_meta_path your_.item.json_path
```


### 5. Offline Evaluation

```
bash evaluate.sh \
     --exp_name your_model_path 
```

---

## 📜 Experimental Configurations

### Stage 1: Codebook Training

| Hyperparameter | Value |
|:---|---:|
| Text Embedding Dimension | 2560 |
| Temporal Encoding Dimension | 768 |
| Number of Codebooks (*M*) | 3 |
| Codes per Codebook (*K*) | 256 |
| Code Dimension (*d*) | 42 |
| Training Epochs | 10,000 |

### Stage 2: Supervised Fine-Tuning (SFT)

| Hyperparameter | Value |
|:---|---:|
| Learning Rate | 3e-4 |
| Batch Size (per GPU) | 1024 |
| Micro Batch Size | 8 |
| Optimizer | AdamW |
| Total Training Epochs | 10 |


<!-- ## 📝 Upcoming Features

We are actively extending MiniOneRec’s capabilities. The following enhancements are already on our roadmap:
* ⏱️ **More SID Construction Algorithms**: forthcoming support for R-VQ, RQ-Kmeans, RQ-OPQ, and RQ-VAE-v2 (PLUM).
* ⚙️ **MiniOneRec-Think**: a module that seamlessly integrates dialogue, reasoning, and personalized recommendation, providing an all-in-one solution for complex interactive scenarios.
* 🔍 **Broader Dataset Support**: additional popular public datasets, including Yelp, to further validate the generality of our algorithms. -->

---


<div align="center">
We welcome contributions from the community! 🤝
</div>
