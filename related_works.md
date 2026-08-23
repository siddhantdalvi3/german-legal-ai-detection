References:
[wu-etal-2025-survey]
[bhattacharjee2024eagledomaingeneralizationframework]
[2401.12070]

There are some studies discussed on different approaches to detect the generated text by LLMs. A survey [wu-etal-2025-survey] has shown many approaches like statistical methods, neural or learning based methods and some other detection strategies as well. Due to the massive improvement in LLM, day by day it's becoming increasingly challenging to find the differentiation in the texts between human and AI generated. Generalization is an important challange to detect because detection may perform well in any specific model or generation settings but it's performance can decrease in another generator.

We know that to train supervised AI-text detectors need to use labelled AI-generated data and human-written data and a detector can perform well in the generated text of seen LLM but this performance can be lower for unseen LLM. [bhattacharjee2024eagledomaingeneralizationframework] tried to addressed this generalization problem in domain-specific generation. This paper showed that it's an important challenge for the detector to provide the best result through generalization to unseen generators.

Another work [2401.12070] proposed another approach, called zero-shot, which can detect AI-generated text without binoculars supervised training. It's advantange is to detect the generated text without labelled training dataset but need to evaluate for any changes in language and domain.
