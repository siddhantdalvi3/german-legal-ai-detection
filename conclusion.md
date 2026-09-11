This research presents one of the largest German legal dataset for AI detection in the world. It comprises 2.9 million German legal sentences drawn from seven different public sources which contain 346,202 AI-generated texts ( i.e. 1,240,903 sentences) and produced by five LLMs with two temperature settings.

A logistic-regression (LR) baseline with character n-grams achieved an AUROC of 0.989. It reaches 98.6\% precision and 82.9\% recall at an FPR below 1\% after calibrating the threshold to 0.906.

This lightweight model outperformed several major complex alternative models. LR trains in ~5 minutes on CPU yet matched a GBERT-LoRA transformer that required several hours on a NVIDIA A40 GPU, 0.992 vs 0.989 AUROC, making LR a simple baseline and the most economical choice for deployment in terms of resources.

German specific pre-training proved that with GBERT (0.992) and German BERT (0.989) do clearly supersede the multilingual XLM-R (0.930) as even in theory it passes the same fact. We understand calibration is critical, as a simple default threshold would produce unrealistic operating points, whereas a threshold which is tuned would hold the FPR less than or equal to 1\%.

In terms of source base analysis, FPR varies by roughly 15 times, from 0.1\% for GESP court decisions to 1.5\% for formulaic statute text in Gesetze-im-Internet, pushing the idea of source-aware thresholds. Finally, we have a model based recall metric which states detection is strongly model-dependent as per-family recall is ranging from 50.8\% for Phi-4 to 98.0\% for Gemma4.

In summary, this project have shown that simple but efficient classifiers trained on specific dataset can provide the strong performance on domain-specific AI text detection.
