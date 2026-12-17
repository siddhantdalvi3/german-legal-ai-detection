LLM is now almost capable to produce convining text ->
therefore detecting these text is increasingly important ->
existing research in detection has limitation, especially across language/domains ->
German is underrepresented compared with English and Legal text is the most important domain ->
German legal NLP already requires domain-specific resources/models ->
Therefore detection in German Legal Text is a meaningful research problem ->
Our project address this by building a reproducible pipeling and establishing baseline results.

===========================

Point 1: LLM is now almost capable to produce convining text

Reference:
@article{wu-etal-2025-survey,
title = "A Survey on {LLM}-Generated Text Detection: Necessity, Methods, and Future Directions",
author = "Wu, Junchao and
Yang, Shu and
Zhan, Runzhe and
Yuan, Yulin and
Chao, Lidia Sam and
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

Validation in our spoken words are always important to justify the facts. And, when it comes on the text that is written by AI is more crucial so that no one can be misguided. For an example, recently during a personal study on the posts of social media have noticed that lost of these contents are created by AI without verifying the claim which turned into chaos between netizens. It's true that AI already became more sophisticated and finding difference between AI generated text and human written by just reading is very tough to all [wu-etal-2025-survey]. This help us to choose this topic because while detection by reading isn't easy just for any content then detection in Legal text needs a huge effort to help people not to find this a deceive material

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

From some recent updates in LLMs, detection becomes challenging because of the significant improvement in AI. [bhattacharjee2024eagledomaingeneralizationframework] mentioned that though supervised detector can perform well in old LLM generated text but for the new LLM there are needs of using new labeled training data. And this approach is also difficult because of newcoming LLMs. That's why there are some realistic problems in generalization in unseen generators. That's why we cannot just heavily rely on a classifier but we need to know the baseline which help us to generalize the German Legal Text.

========================

Point 3: existing research in detection has limitation, especially across language/domains ->

Reference:
@inproceedings{macko-etal-2023-multitude,
title = "{MULTIT}u{DE}: Large-Scale Multilingual Machine-Generated Text Detection Benchmark",
author = "Macko, Dominik and
Moro, Robert and
Uchendu, Adaku and
Lucas, Jason and
Yamashita, Michiharu and
Pikuliak, Mat{\'u}{\v{s}} and
Srba, Ivan and
Le, Thai and
Lee, Dongwon and
Simko, Jakub and
Bielikova, Maria",
editor = "Bouamor, Houda and
Pino, Juan and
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

MULTITuDE [macko-etal-2023-multitude], which is a novel benchmarking dataset for multilingual which contains more than 70 thousands text in 11 different languages. They have tested several methods like Black-box, statistical, fine-tuning and found fine-tuning detector is outformed over other two detectors. But they also have noticed that this is still far from perfect. That means good performance in English doesn't always mean that it can provide the same result in other languages.

========================

Point 4: German is underrepresented compared with English ->

Reference:
@misc{chan2020germanslanguagemodel,
title={German's Next Language Model},
author={Branden Chan and Stefan Schweter and Timo Möller},
year={2020},
eprint={2010.10906},
archivePrefix={arXiv},
primaryClass={cs.CL},
url={https://arxiv.org/abs/2010.10906},
}

@inproceedings{scheible-schmitt-frei-2025-geistbert,
title = "{G}eist{BERT}: Breathing Life into {G}erman {NLP}",
author = "Scheible-Schmitt, Raphael and
Frei, Johann",
editor = "Das, Sudhansu Bala and
Mishra, Pruthwik and
Singh, Alok and
Muhammad, Shamsuddeen Hassan and
Ekbal, Asif and
Das, Uday Kumar",
booktitle = "Proceedings of the Workshop on Beyond English: Natural Language Processing for all Languages in an Era of Large Language Models",
month = sep,
year = "2025",
address = "Varna, Bulgaria",
publisher = "INCOMA Ltd., Shoumen, BULGARIA",
url = "https://aclanthology.org/2025.globalnlp-1.6/",
pages = "42--50",
}

Some studies also suggested that while any random detector doesn't perform well in any other language except English, especially for German language, there should be some specific detectors like German BERT and ELECTRA [chan2020germanslanguagemodel]. While testing over 160GB of text from different sources found a massive improvement in detection. Another research on GeistBERT [scheible-schmitt-frei-2025-geistbert] discovered a signicant result even better than German BERT and ELECTRA

========================

Point 4: Legal text is the most important domain ->

Reference:
@inproceedings{irrgang-etal-2024-features,
title = "Features and Detectability of {G}erman Texts Generated with Large Language Models",
author = "Irrgang, Verena and
Solopova, Veronika and
Zeiler, Steffen and
Nickel, Robert M. and
Kolossa, Dorothea",
editor = "Luz de Araujo, Pedro Henrique and
Baumann, Andreas and
Gromann, Dagmar and
Krenn, Brigitte and
Roth, Benjamin and
Wiegand, Michael",
booktitle = "Proceedings of the 20th Conference on Natural Language Processing (KONVENS 2024)",
month = sep,
year = "2024",
address = "Vienna, Austria",
publisher = "Association for Computational Linguistics",
url = "https://aclanthology.org/2024.konvens-main.27/",
pages = "264--280"
}

@inproceedings{chalkidis-etal-2020-legal,
title = "{LEGAL}-{BERT}: The Muppets straight out of Law School",
author = "Chalkidis, Ilias and
Fergadiotis, Manos and
Malakasiotis, Prodromos and
Aletras, Nikolaos and
Androutsopoulos, Ion",
editor = "Cohn, Trevor and
He, Yulan and
Liu, Yang",
booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2020",
month = nov,
year = "2020",
address = "Online",
publisher = "Association for Computational Linguistics",
url = "https://aclanthology.org/2020.findings-emnlp.261/",
doi = "10.18653/v1/2020.findings-emnlp.261",
pages = "2898--2904"
}

Another study on German Text [irrgang-etal-2024-features] have shown that there are lots of research on the linguistic features but still due to complex language structure of German there could be some detectable differences between AI-Generated Text and Human-Written text. Which means that research cannot be stopped but seeking more effors especially in legal text. From Chalkidis et al. [chalkidis-etal-2020-legal], we can see that adaptation strategies for general BERT doesn't work seamlessly on German Legal text. It requires domain-specific pretraining and prepare legal BERT.

========================

Point 5: German legal NLP already requires domain-specific resources/models ->

Reference:
@inproceedings{niklaus-etal-2024-multilegalpile,
title = "{M}ulti{L}egal{P}ile: A 689{GB} Multilingual Legal Corpus",
author = {Niklaus, Joel and
Matoshi, Veton and
St{\"u}rmer, Matthias and
Chalkidis, Ilias and
Ho, Daniel},
editor = "Ku, Lun-Wei and
Martins, Andre and
Srikumar, Vivek",
booktitle = "Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
month = aug,
year = "2024",
address = "Bangkok, Thailand",
publisher = "Association for Computational Linguistics",
url = "https://aclanthology.org/2024.acl-long.805/",
doi = "10.18653/v1/2024.acl-long.805",
pages = "15077--15094",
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
author = "Macko, Dominik and
Moro, Robert and
Uchendu, Adaku and
Lucas, Jason and
Yamashita, Michiharu and
Pikuliak, Mat{\'u}{\v{s}} and
Srba, Ivan and
Le, Thai and
Lee, Dongwon and
Simko, Jakub and
Bielikova, Maria",
editor = "Bouamor, Houda and
Pino, Juan and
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

However, previously there were limited resources of legal data which led to less work on this domain. MultiLegalPile [niklaus-etal-2024-multilegalpile] also claimed that high-quality legal dataset were always on demand for the research. By the way, now we have a good amount of publicly available resources and have the opportunity to have the reproducible experiments.

Binoculars which is a zero-shot-detector uses probabilty-based comparison from any pretrained model without proper training data and may show strong results in AI-generated text. But it works well in English rather than any other languages like German and especially German legal text.

Already we have seen in some studies like [Eagle], [MULTITuDE] there are serious problems in unseen LLM and another question arise here that if a detector perform well in any other domain or language then how it will be in German legal text. And this triggerd us to work on this project that rather developing a model we can use the existing models with public resources, establish a baseline and prepare a reproducible experiment setup with the mesurement for the future research.

========================================== All Together ==================================

Validation in our spoken words are always important to justify the facts. And, when it comes on the text that is written by AI is more crucial so that no one can be misguided. For an example, recently during a personal study on the posts of social media have noticed that lost of these contents are created by AI without verifying the claim which turned into chaos between netizens. It's true that AI already became more sophisticated and finding difference between AI generated text and human written by just reading is very tough to all [wu-etal-2025-survey]. This help us to choose this topic because while detection by reading isn't easy just for any content then detection in Legal text needs a huge effort to help people not to find this a deceive material.

From some recent updates in LLMs, detection becomes challenging because of the significant improvement in AI. [bhattacharjee2024eagledomaingeneralizationframework] mentioned that though supervised detector can perform well in old LLM generated text but for the new LLM there are needs of using new labeled training data. This approach is also difficult because of newcoming LLMs and creating some realistic problems in generalization in unseen generators. We just cannot just heavily rely on a classifier but need to know the baseline which help us to generalize the German Legal Text.

MULTITuDE [macko-etal-2023-multitude], which is a novel benchmarking dataset for multilingual contains more than 70 thousands text in 11 different languages. They have tested several methods like Black-box, statistical, fine-tuning and found fine-tuning detector is outformed over other two detectors. But this is still far from perfect. That means good performance in English doesn't always mean that it can provide the same result in other languages.

Some studies also suggested that as any random detector doesn't perform well in any other language except English, especially for German language, there should be specific model for German language like German BERT and ELECTRA [chan2020germanslanguagemodel] can provide advantages. While testing over 160GB of text from different sources found a massive improvement for German NLP. Another research on GeistBERT [scheible-schmitt-frei-2025-geistbert] discovered a significant result even better than German BERT and ELECTRA.

Another study on German Text [irrgang-etal-2024-features] have shown that there are lots of research on the linguistic features but still due to complex language structure of German there could be some detectable differences between AI-Generated Text and Human-Written text. Which means that research are seeking more effors especially in legal text. From Chalkidis et al. [chalkidis-etal-2020-legal], adaptation strategies for general BERT doesn't work effectively on German Legal text. It requires domain-specific pretraining and prepare legal BERT. Alongside, Binoculars which is a zero-shot-detector uses probabilty-based comparison from any pretrained model without proper training data and may show strong results in AI-generated text. But it works well in English rather than any other languages like German and especially German legal text.

However, previously there were limited resources of legal data caused less work on this domain. MultiLegalPile [niklaus-etal-2024-multilegalpile] also claimed that high-quality legal dataset were always on demand for the research. By the way, now we have a good amount of publicly available resources and have the opportunity to have the reproducible experiments. Already we have seen in some studies like [Eagle], [MULTITuDE] there are serious problems in unseen LLM and another question arise here that if a detector perform well in any other domain or language then how it will be in German legal text. And this triggerd us to work on this project that rather developing a model we can use the existing models with public resources, establish a baseline and prepare a reproducible experiment setup with the mesurement for the future research.
