Large Language Models have reached such an accuracy level where their outputs are likely to be the same as human-written text [wu-etal-2025-survey,]. This ability raises concerns across multiple domains, including academic dishonesty [WeberWulff2023] and the slow disintegration of trust in the digital world. A reliable AI-generated text detection system is therefore urgently needed. Most existing datasets and AI detectors largely focus on English.We found two multilingual works: MULTITuDE [macko-etal-2023-multitude] and M4 — which include German as a secondary language with limited domain coverage. In the sector of law and public administration, no dedicated dataset or detector exists for the German language. Legal texts present several challenges: they often contain long and complex sentences, specialised terminology and formulaic structures which mainly differs from general domain texts. Following are the contributions which deal with the aforementioned complications: 
1. We built and released a reproducible dataset of  2.9 million German legal sentences collected from seven public sources including statutes, court decisions, parliamentary documents, and legal commentaries. 
2. A complete preprocessing pipeline using spaCy is developed for German sentence splitting, along with idempotent mining scripts and pre-split caching for reproducibility. 
3. We evaluate two baseline classifiers - Logistic Regression (LR) and Random Forest (RF) with character n-gram features, achieving strong results with remarkably low false positive rates. 
4. We describe a generation pipeline that will produce 346,202 AI-generated German legal sentences using five LLMs with zero-shot prompting at two temperature settings. 
5. We study the false positive trade-off across different legal sources and model types and families, to propose thresholding strategies suitable for sensitive legal applications where false accusations are unacceptable.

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