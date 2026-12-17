Across the duration of our work, we have some other ideas but put off due to the time. Adding these ideas could help more to improve our work. Following we have discussed these ideas:

Cross Model Generalization:
Initially we have started training on four out of five LLM and kept one aside. We kept iterating our model training but on the next training run we changed the LLMs. However, with this method, we improved specific characteristics and pattern recognition.

<!-- we start training on four out of the five llm and we keep one llm aside. And we keep iterating our model training but on the next training run we change the LLMs. Hence with this method we improved specific characteristics and pattern recognition. -->

Source Aware Thresholds:
We have 8 different types of sources and every source is unique in terms of template, vocabulary, semantic, and formatting. From the collected all dataset, one is the most formatted and short sentenced factual dataset, called gesetezem-internet, which is very short and formulaic. This template can be use by both the human and AI and might seem similar and repetitive. But, at the same time we have another type of dataset like gesp which is court rullings and it's contain arguments, motions, debate, sessions, and most importantly it's quite different in every German state. Hence, we can see that one simple threshold for evaluating such varried data sources are not enough to provide an accurate output. Our conclusion claimed that further development in source aware threshold are required.

<!-- We have 8 different types of sources and every source is different in terms of template, vocabulary, semantic, and format. So how it works in our case is that because we have huge dataset and most formatted short sentenced factual dataset called gesetezem-internet dataset which are very short and more like formulaic. So as we can understand this templace can be use by different human and AI and might seem similar and repetitive. But at the same time we have other type of dataset like gesp. These are court rullings and they contain arguments, motions, debate, sessions, and they changed for every state. Hence we can see that one simple threshold for evaluating such varried data sources are not enough to provide us an accurate output. Our conclusion said that further development in source aware threshold are required. -->

Newer/Unseen LLMs:
we were running the evaluation and validation test on newly released models because they can show better writing style compared to the one used for our AI generated text.

<!-- Running evaluation and validation test on newly released models. As they can show better writing style compared to the once used for our AI generated text. -->

Model Attribution:
Currently our classifiers tell about if the input text is either human or AI. But it could be better of stating that if the input text is AI then which AI model would have generated or all assisted.

<!-- Right now our classifiers tell about if the input text is either human or AI but further details of stating if the input text is AI which AI model would have generated or all assisted. -->

Stronger Transformers:
If we could use larger transformer model, the accuracy and precision could be improved if we can develop further. Our current architecture restrict us to go down this road due the hardware complications. Though it's our expectation but in theory it provides better solution.

<!-- If further development can be done and if the accuracy and precision of the output can be improved it can be done via a larger transformer model. Our current architecture in terms of hardware does restrict us to go down this road but in theory does provide better solution. -->

One-class/ourlier detection:
We didn't proceed in this direction for classifier development because our current goal was classical binary detection. if we have to consider the real world scenarios, there are three states of input text of classification. First is human written, second is AI written, and third is AI assistance. If we would have done one class classifier training then it disproportionate as we wouldn't understand by what factor of any given text is AI assisted. But we can try this method in the future to analyze the performance of the detection.

<!-- We didn't proceed in this direction for classifier development because our current goal was classical binary detection. if we have to consider the real world scenarios, there are three states of input text of classification. First is human written, second is AI written, and third is AI assistance. If we would have done one class classified training then it was disproportionate as we wouldn't understand by what factor is any given text is AI assisted. But we can try this method in the future to analyze the performance of the detection. -->
