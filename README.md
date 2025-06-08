# RSA-Between-ERP_RSMs-And-Places365CNN-Activations

This repository contains the code, data processing pipeline, and analyses for my Master's thesis:  
**“Exploring the Shared Representations Between CNNs and ERP Responses to Natural Scenes”**

## 1. 🧠 Overview

Understanding how the human brain processes natural scenes is a fundamental question within cognitive neuroscience. Numerous studies have used Representational Similarity Analysis (RSA) to compare deep neural network activations with fMRI and MEG signals, showing hierarchical correspondences in visual processing. However, while relatively few studies have applied RSA between convolutional neural network (CNN) activations and EEG data, to our knowledge, our work is the first to apply this methodology to examine attentional state and stimulus representativeness influence this alignment during natural scene perception. In this thesis, a fine-tuned ResNet18-Places365 model achieving 90.97% scene classification accuracy served as the computational basis for extracting image similarity structures. EEG data were preprocessed and averaged into event-related potentials (ERPs), which were used to construct Representational Similarity Matrices (RSMs) for comparison with model layers. Additionally, an analysis using a support vector machine (SVM) identified significant ERP clusters differentiating good and bad stimuli. RSA results revealed that mid-to-late CNN layers correlated significantly with EEG responses, particularly around 256–312 ms post-stimulus, under both attention conditions. Notably, good exemplars showed a consistent alignment with deeper CNN layers, while bad exemplars under the attention condition elicited stronger neural-model correspondence in mid-level layers. These findings support the interpretation of the N300 as reflecting mid-to-high-level perceptual processes and demonstrate that meaningful brain-CNN alignment persists even during distraction.

- **Goal:** To investigate whether CNN representations align with EEG signals during natural scene viewing, and how this alignment is modulated by:
  - Image representativeness (good vs. bad exemplars)
  - Attentional state (attended vs. distracted)
- **Methods:** EEG recording, RSA, CNN feature extraction (Places365), SVM classification
- **Focus ERP component:** N300

## 2. Pipeline

The analysis pipeline used to compare human EEG responses with DNN representations using RSA. A total of 720 real-world scene images were shown to participants while EEG data were recorded under
attended and distracted conditions. Significant EEG clusters were identified using SVM classification, and RSMs were computed for each cluster. The same images were passed through a fine-tuned DNN, and RSMs were computed at a total of 17 layers. Spearman correlation was then used to compare EEG-based and DNN-based RSMs, separately for good and bad exemplars, yielding RSA scores that quantify the
alignment between brain and model representations.

![Project pipeline](/Figures/Methodology/Pipeline.png)

## 3. 📁 Repository Structure

```bash
├── EEG_ERP (storing EEG files and ERP files. Contact us to get those files)
├── Figures (containing figures listed in our report)
│   ├── Methodology
│   └── RSA_results
├── Places365-RestNet18-Finetuned
│   ├── places365 (cloned from https://github.com/CSAILVision/places365.git)
│   ├── RSM_files (containing .mat file storing CNN layers RSMs)
│   ├── scenes_all (containing 720 stimuli)
│   └── scenes_all_6_categories (containing 720 stimuli divided into 6 categories)
├── RSA
│   └── Individual_RSA_Results (containing RSA boxplots)
├── SVM-SignificantClusters-Decoded
├── CSE_Master_Thesis_Hung_Trinh.pdf (Master thesis report)
└── README.md
```

## 4. Project usage

To replicate this project, you need to do the following steps in order:

- Preprocess EEG data
- SVM to decode significant clusters from ERP
- Fine-tune Places365-RestNet18 model
- Perform representational similarity analysis (RSA)

### Step 1: Preprocess EEG data

To get our raw data, please contact us to get access to raw EEG files or ERP files. In summary, there are few steps to preprocess EEG files to make them available for analysis:

- Eye Blinks And Saccades Removal
- Bandpass Filtering
- Event Relabeling
- Bin Assigning
- Bin-Based Epochs Extraction
- Artifact Epochs Detection
- ERPs Calculation

### Step 2: Decode significant clusters from ERP data using support vector machine (SVM)

- Run file [SVM_EEG_epoch 2.R](/SVM-SignificantClusters-Decoded/SVM_EEG_epochs%202.R) to get significant clusters.

### Step 3: Fine-tune Places365-RestNet18 model

- Run steps 3, 4, 6 in file [Final_version_AG.ipynb](/Places365-RestNet18-Finetuned/Final_version_AG.ipynb)

### Step 4: Perform representational similarity analysis (RSA)

- Run file [RSA_Spearman_Individual_Realworld_Searchlight.m](/RSA/RSA_Spearman_Individual_Realworld_Searchlight.m). You will get [RSA_ttest_result.csv](/RSA/RSA_ttest_results.csv), which stores statistical values from one-sample t-tests:

* tValue: the t-statistic for each condition (e.g., good vs. bad, attended vs. distracted).

* pValue: the corresponding p-value (one-sided test, mean > 0).

* significant: binary indicator of significance (1 = significant, 0 = not significant).

## 5. 📬 Contact info

** Note: ** To know more about each step and results, please read our full [report file](/CSE_Master_Thesis_Hung_Trinh.pdf)

For questions or collaboration inquiries, feel free to reach out:

- Gmail: trinhmanhhung009@gmail.com
