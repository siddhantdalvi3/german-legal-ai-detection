LLM is now almost capable to produce convining text -> 
therefore detecting these text is increasingly important ->
existing research in detection has limitation, especially across language/domains ->
German is underrepresented compared with English ->
Legal text is the most important domain ->
German legal NLP already requires domain-specific resources/models ->
Therefore detection in German Legal Text is a meaningful research problem ->
Our project address this by building a reproducible pipeling and establishing baseline results.

===========================

Point 1: LLM is now almost capable to produce convining text

Reference:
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
    pages = "275--338",
}

Validation in our spoken words are always important to justify the facts. And, when it comes on the text that is written by AI is more crucial so that no one can be misguided. For an example, recently during a personal study on the posts of social media have noticed that lost of these contents are created by AI without verifying the claim which turned into chaos between netizens. It's true that AI already became more sophisticated and finding difference between AI generated text and human written by just reading is very tough to all (Ref). This help us to choose this topic because while detection by reading isn't easy just for any content then detection in Legal text needs a huge effort to help people not to find this a deceive material

========================

Point 2: therefore detecting these text is increasingly important ->

Reference:
@misc{bhattacharjee2024eagledomaingeneralizationframework,
      title={EAGLE: A Domain Generalization Framework for AI-generated Text Detection}, 
      author={Amrita Bhattacharjee and Raha Moraffah and Joshua Garland and Huan Liu},
      year={2024},
      eprint={2403.15690},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2403.15690}, 
}

From some recent updates in LLMs, detection becomes challenging because of the significant improvement in AI. (bhattacharjee2024eagledomaingeneralizationframework) mentioned that though supervised detector can perform well in old LLM generated text but for the new LLM there are needs of using new labeled training data. And this approach is also difficult because of newcoming LLMs. That's why there are some realistic problems in generalization in unseen generators. That's why we cannot just heavily rely on a classifier but we need to know the baseline which help us to generatlize the German Legal Text.