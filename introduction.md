============== Old Version ============

Large Language Models have reached such an accuracy level where their outputs are likely to be the same as human-written text [wu-etal-2025-survey,]. This ability raises concerns across multiple domains, including academic dishonesty [WeberWulff2023] and the slow disintegration of trust in the digital world. A reliable AI-generated text detection system is therefore urgently needed. Most existing datasets and AI detectors largely focus on English.We found two multilingual works: MULTITuDE [macko-etal-2023-multitude] and M4 — which include German as a secondary language with limited domain coverage. In the sector of law and public administration, no dedicated dataset or detector exists for the German language. Legal texts present several challenges: they often contain long and complex sentences, specialised terminology and formulaic structures which mainly differs from general domain texts. Following are the contributions which deal with the aforementioned complications: 
1. We built and released a reproducible dataset of 2.9 million German legal sentences collected from seven public sources including statutes, court decisions, parliamentary documents, and legal commentaries. 
2. A complete preprocessing pipeline using spaCy is developed for German sentence splitting, along with idempotent mining scripts and pre-split caching for reproducibility. 
3. We evaluate two baseline classifiers - Logistic Regression (LR) and Random Forest (RF) with character n-gram features, achieving strong results with remarkably low false positive rates. 
4. We describe a generation pipeline that will produce 346,202 AI-generated German legal sentences using five LLMs with zero-shot prompting at two temperature settings. 
5. We study the false positive trade-off across different legal sources and model types and families, to propose thresholding strategies suitable for sensitive legal applications where false accusations are unacceptable.

============== New Version ============

Large Language Models can generate text which sometimes very difficult to distinguish from human-written text [wu-etal-2025-survey] which raises concerns across multiple domains, including academic dishonesty [WeberWulff2023] and the slow disintegration of trust in the digital world. In some important areas where human and insitituitions consider about written information need to identify the authenticity of AI-generated text. Detection in generated content is now more demanding in academic writing, public communication, legal information etc.
It's incresingly difficult to make the difference between AI-generated text and human-written just by reading the text and that's why research has been conducted on automatic detection methods. There are lots of approaches like statistical or feature-based methods, machine-learning classifiers, transformer-based methods, zero-shots methods etc [wu-etal-2025-survey, hans2024spottingllmsbinocularszeroshot] but performance of these detectors are not simillar all the time. In particular, generalization can be challenging in unseen LLMs, different languages or domains because detectors can probably work well in known generators but this performance can change in unseen or new generators [bhattacharjee2024eagledomaingeneralizationframework].
Most of the existing research on detection are English language oriented and while there are research on Multilingual detection, performance is not equivalent across all languages. Macko et al. [macko-etal-2023-multitude] evaluated AI-generated text detection on 11 different languages using MULTITuDE benchmark. They have compared different detection approaches and they found that it's a challenge in language-specific generalization. As a result, we cannot consider the result of English language in German. However, research also executed in German AI-generated text and Irrgang et al. [irrgang-etal-2024-features] investigated linguistic features and detectability of German LLM-generated text.
German legal text and general text are not the same. Vocabulary and terminology in legal documents are very specialised and structure of sentences can often be complex and lengthy. In legal documents, the expression is formulaic or domain-specific so it's uncertain to consider the result of AI-detection of general-domain in German legal text. Research on domain-specific language modeling in Legal NLP has been tried previously as well. Chalkidis et al. [chalkidis-etal-2020-legal] have shown domain-specific pretraining on legal domain is significantly important. This implies that, rather than treating lgeal text as general, it's necessary to consider domain-specific charateristics.
Our project doesn't have any goal the create the new state-of-the-art detector but we want to produce reproducible baseline using existing detection approaches on German legal domain. That's why we have collected human-written dataset from publicly available German legal sources and generated AI text using different LLM models from these resources. Then using selected baseline models, we have evaluated binery classification between human and AI generated text. Also, analyzed the behaviour of detectors and false-positive trade-off between legal sources and generated text. Lastly, to reproduce the whole process, we have documented the pipeline from data preparation to evaluation.
The structure of the report is as follows: we started the description with the Motivation and Project Progress. This follows with a detailed explanation of our working strategy. The third part shows our project implementation in Section 6. Then we have also discussed the Result and Limitations of our project in Section 8. Related Works, Reports and our answers, Future Improvements also discussed the order so that anyone can understand very easily in a order. Lastly we have the summary of work (Section 11) and demonstrations.


@article{wu-etal-2025-survey,
    title = "A Survey on {LLM}-Generated Text Detection: Necessity, Methods, and Future Directions",
    author = "Wu, Junchao  and
      Yang, Shu  and
      Zhan, Runzhe  and
      Yuan, Yulin  and
      Chao, Lidia Sam  and
      Wong, Derek Fai",
    journal = "Computational Linguistics",
    volume = "51",
    number = "1",
    month = mar,
    year = "2025",
    address = "Cambridge, MA",
    publisher = "MIT Press",
    url = "https://aclanthology.org/2025.cl-1.8/",
    doi = "10.1162/coli_a_00549",
    pages = "275--338"
}

@article{WeberWulff2023,
  author    = {Weber-Wulff, Debora and Anohina-Naumeca, Alla and Bjelobaba, Sonja and Gai{\v{z}}auskait{\.{e}}, Inga and Glendinning, Irene and Khan, Zeenath Reza and Kravjar, J{\'{a}}n and Haushofer, M{\"{a}}rtha and {v}an {V}alkenhoef, Olle and {v}an {H}aarlem, Mary},
  title     = {Testing of Detection Tools for {AI}-Generated Text},
  journal   = {International Journal for Educational Integrity},
  volume    = {19},
  number    = {1},
  pages     = {26},
  year      = {2023},
  publisher = {Springer},
  doi       = {10.1007/s40979-023-00146-z},
  url       = {https://doi.org/10.1007/s40979-023-00146-z}
}

@misc{hans2024spottingllmsbinocularszeroshot,
      title={Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text}, 
      author={Abhimanyu Hans and Avi Schwarzschild and Valeriia Cherepanova and Hamid Kazemi and Aniruddha Saha and Micah Goldblum and Jonas Geiping and Tom Goldstein},
      year={2024},
      eprint={2401.12070},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2401.12070}, 
}

@misc{bhattacharjee2024eagledomaingeneralizationframework,
      title={EAGLE: A Domain Generalization Framework for AI-generated Text Detection}, 
      author={Amrita Bhattacharjee and Raha Moraffah and Joshua Garland and Huan Liu},
      year={2024},
      eprint={2403.15690},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2403.15690}, 
}

@inproceedings{macko-etal-2023-multitude,
    title = "{MULTIT}u{DE}: Large-Scale Multilingual Machine-Generated Text Detection Benchmark",
    author = "Macko, Dominik  and
      Moro, Robert  and
      Uchendu, Adaku  and
      Lucas, Jason  and
      Yamashita, Michiharu  and
      Pikuliak, Mat{\'u}{\v{s}}  and
      Srba, Ivan  and
      Le, Thai  and
      Lee, Dongwon  and
      Simko, Jakub  and
      Bielikova, Maria",
    editor = "Bouamor, Houda  and
      Pino, Juan  and
      Bali, Kalika",
    booktitle = "Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing",
    month = dec,
    year = "2023",
    address = "Singapore",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.emnlp-main.616/",
    doi = "10.18653/v1/2023.emnlp-main.616",
    pages = "9960--9987",
}

@inproceedings{irrgang-etal-2024-features,
    title = "Features and Detectability of {G}erman Texts Generated with Large Language Models",
    author = "Irrgang, Verena  and
      Solopova, Veronika  and
      Zeiler, Steffen  and
      Nickel, Robert M.  and
      Kolossa, Dorothea",
    editor = "Luz de Araujo, Pedro Henrique  and
      Baumann, Andreas  and
      Gromann, Dagmar  and
      Krenn, Brigitte  and
      Roth, Benjamin  and
      Wiegand, Michael",
    booktitle = "Proceedings of the 20th Conference on Natural Language Processing (KONVENS 2024)",
    month = sep,
    year = "2024",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.konvens-main.27/",
    pages = "264--280"
}